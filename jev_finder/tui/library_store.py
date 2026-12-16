"""Persistent local library for boards, target logos, saved API key, and auto-recorded run replays.

All user data is stored strictly under a user-local cache directory
(`~/.cache/typesafe-logo-finder`, overridable via `TYPESAFE_LOGO_FINDER_DATA_DIR`),
so images, logos, saved keys, and replays persist cleanly across launches, mode swaps,
and `uvx` runs without ever touching the repository working tree.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import mimetypes
import os
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

_LOG = logging.getLogger(__name__)

DEFAULT_BOARD_TYPESAFE = "default:typesafe"
DEFAULT_BOARD_TOYS = "default:toys"
DEFAULT_LOGO_TYPESAFE = "default:typesafe_logo"
MAX_SAVED_RUNS = 30
MAX_FIND_ALL_REFS = 6

_SAFE_ID_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-:")


def default_data_dir() -> Path:
    override = os.environ.get("TYPESAFE_LOGO_FINDER_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "typesafe-logo-finder"


def _is_safe_id(item_id: str) -> bool:
    return bool(item_id) and len(item_id) <= 80 and all(ch in _SAFE_ID_CHARS for ch in item_id)


def _guess_image_meta(raw: bytes, fallback_ext: str = ".jpg") -> tuple[int, int, str, str]:
    """Return `(width, height, ext, content_type)` for any PIL-readable image (incl. GIF/WebP)."""
    with Image.open(io.BytesIO(raw)) as im:
        w, h = im.size
        fmt = (im.format or "").upper()
    ext_map = {
        "PNG": (".png", "image/png"),
        "JPEG": (".jpg", "image/jpeg"),
        "JPG": (".jpg", "image/jpeg"),
        "WEBP": (".webp", "image/webp"),
        "GIF": (".gif", "image/gif"),
        "BMP": (".bmp", "image/bmp"),
    }
    ext, ctype = ext_map.get(fmt, (fallback_ext, mimetypes.guess_type(f"x{fallback_ext}")[0] or "image/jpeg"))
    return int(w), int(h), ext, ctype


class LibraryStore:
    """Thread-safe local JSON + file store for boards, logos, saved API key, and run replays."""

    def __init__(
        self,
        *,
        data_dir: Path | None = None,
        default_board_path: Path,
        default_logo_path: Path,
        toys_board_path: Path,
    ) -> None:
        self.root = (data_dir or default_data_dir()).resolve()
        self.boards_dir = self.root / "boards"
        self.logos_dir = self.root / "logos"
        self.runs_dir = self.root / "runs"
        self.state_file = self.root / "library.json"
        self.key_file = self.root / "saved_api_key.txt"

        self.default_board_path = default_board_path
        self.default_logo_path = default_logo_path
        self.toys_board_path = toys_board_path
        self._lock = threading.Lock()

        for d in (self.root, self.boards_dir, self.logos_dir, self.runs_dir):
            d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Internal state helpers
    # ------------------------------------------------------------------
    def _load_state_unlocked(self) -> dict[str, Any]:
        default_state: dict[str, Any] = {
            "hidden_defaults": [],
            "hidden_default_logos": [],
            "boards": [],
            "logos": [],
            "selected_board_id": DEFAULT_BOARD_TYPESAFE,
            "selected_logo_id": DEFAULT_LOGO_TYPESAFE,
            "selected_find_ref_id": "",
            "selected_find_all_ref_ids": [],
        }
        if not self.state_file.is_file():
            return default_state
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                _LOG.warning(
                    "Library state at %s is not a JSON object; resetting to defaults.",
                    self.state_file,
                )
                return default_state
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            _LOG.warning(
                "Could not load library state from %s (%s); resetting to defaults.",
                self.state_file,
                exc,
            )
            return default_state
        for k, v in default_state.items():
            raw.setdefault(k, list(v) if isinstance(v, list) else v)
        if not isinstance(raw.get("selected_find_ref_id"), str):
            raw["selected_find_ref_id"] = ""
        raw_find_all = raw.get("selected_find_all_ref_ids")
        if isinstance(raw_find_all, list):
            deduped_refs: list[str] = []
            seen_refs: set[str] = set()
            for rid in raw_find_all:
                s_rid = str(rid or "").strip()
                if s_rid and _is_safe_id(s_rid) and s_rid not in seen_refs:
                    seen_refs.add(s_rid)
                    deduped_refs.append(s_rid)
                    if len(deduped_refs) >= MAX_FIND_ALL_REFS:
                        break
            raw["selected_find_all_ref_ids"] = deduped_refs
        else:
            raw["selected_find_all_ref_ids"] = []
        # Drop any custom entries whose underlying file vanished
        raw["boards"] = [
            b for b in raw["boards"]
            if isinstance(b, dict) and b.get("filename") and (self.boards_dir / str(b["filename"])).is_file()
        ]
        raw["logos"] = [
            lg for lg in raw["logos"]
            if isinstance(lg, dict) and lg.get("filename") and (self.logos_dir / str(lg["filename"])).is_file()
        ]
        return raw

    def _save_state_unlocked(self, state: dict[str, Any]) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(self.state_file)

    def _default_board_entries(self, hidden: set[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if self.default_board_path.is_file() and DEFAULT_BOARD_TYPESAFE not in hidden:
            out.append(
                {
                    "id": DEFAULT_BOARD_TYPESAFE,
                    "name": "TypeSafe Board",
                    "meta": "1671×941 · Logo hunt",
                    "width": 1671,
                    "height": 941,
                    "is_default": True,
                    "url": f"/api/library/image/board/{DEFAULT_BOARD_TYPESAFE}",
                }
            )
        if self.toys_board_path.is_file() and DEFAULT_BOARD_TOYS not in hidden:
            out.append(
                {
                    "id": DEFAULT_BOARD_TOYS,
                    "name": "Toys Spread",
                    "meta": "2560×1595 · Crowd",
                    "width": 2560,
                    "height": 1595,
                    "is_default": True,
                    "url": f"/api/library/image/board/{DEFAULT_BOARD_TOYS}",
                }
            )
        return out

    def _default_logo_entries(self, hidden: set[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if self.default_logo_path.is_file() and DEFAULT_LOGO_TYPESAFE not in hidden:
            out.append(
                {
                    "id": DEFAULT_LOGO_TYPESAFE,
                    "name": "typesafeLogo.png",
                    "meta": "148×148 · Default",
                    "width": 148,
                    "height": 148,
                    "is_default": True,
                    "url": f"/api/library/image/logo/{DEFAULT_LOGO_TYPESAFE}",
                }
            )
        return out

    # ------------------------------------------------------------------
    # Saved API key (strictly local disk; NEVER returned in plaintext)
    # ------------------------------------------------------------------
    def get_saved_api_key(self) -> str:
        with self._lock:
            if not self.key_file.is_file():
                return ""
            try:
                return self.key_file.read_text(encoding="utf-8").strip()
            except OSError as exc:
                _LOG.warning("Could not read saved API key from %s: %s", self.key_file, exc)
                return ""

    def save_api_key(self, raw_key: str) -> bool:
        clean = str(raw_key or "").strip()
        if not clean:
            return False
        with self._lock:
            self.key_file.write_text(clean, encoding="utf-8")
            with contextlib.suppress(OSError):
                os.chmod(self.key_file, 0o600)
        return True

    def delete_api_key(self) -> None:
        with self._lock:
            if self.key_file.is_file():
                try:
                    self.key_file.unlink()
                except OSError as exc:
                    _LOG.warning("Could not remove saved API key %s: %s", self.key_file, exc)

    def saved_key_summary(self) -> dict[str, Any]:
        key = self.get_saved_api_key()
        if not key:
            return {"has_saved_key": False, "saved_key_hint": ""}
        hint = f"{key[:3]}••••{key[-2:]}" if len(key) >= 8 else "Saved locally"
        return {"has_saved_key": True, "saved_key_hint": hint}

    # ------------------------------------------------------------------
    # Boards & Logos CRUD
    # ------------------------------------------------------------------
    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            st = self._load_state_unlocked()
            hidden_b = set(st.get("hidden_defaults") or [])
            hidden_l = set(st.get("hidden_default_logos") or [])

            boards = self._default_board_entries(hidden_b) + [
                {
                    "id": b["id"],
                    "name": b["name"],
                    "meta": f"{b.get('width', '?')}×{b.get('height', '?')} · Saved",
                    "width": b.get("width", 0),
                    "height": b.get("height", 0),
                    "is_default": False,
                    "url": f"/api/library/image/board/{b['id']}",
                }
                for b in st.get("boards") or []
            ]
            logos = self._default_logo_entries(hidden_l) + [
                {
                    "id": lg["id"],
                    "name": lg["name"],
                    "meta": f"{lg.get('width', '?')}×{lg.get('height', '?')} · Saved",
                    "width": lg.get("width", 0),
                    "height": lg.get("height", 0),
                    "is_default": False,
                    "url": f"/api/library/image/logo/{lg['id']}",
                }
                for lg in st.get("logos") or []
            ]

            board_ids = {b["id"] for b in boards}
            sel_board = str(st.get("selected_board_id") or "")
            if sel_board not in board_ids:
                sel_board = boards[0]["id"] if boards else ""

            logo_ids = {lg["id"] for lg in logos}
            sel_logo = str(st.get("selected_logo_id") or "")
            if sel_logo not in logo_ids:
                sel_logo = logos[0]["id"] if logos else ""

            sel_find_ref = str(st.get("selected_find_ref_id") or "")
            if sel_find_ref not in logo_ids:
                sel_find_ref = ""

            sel_find_all_refs: list[str] = []
            seen_find_all: set[str] = set()
            for rid in st.get("selected_find_all_ref_ids") or []:
                s_rid = str(rid or "")
                if s_rid in logo_ids and s_rid not in seen_find_all:
                    seen_find_all.add(s_rid)
                    sel_find_all_refs.append(s_rid)
                    if len(sel_find_all_refs) >= MAX_FIND_ALL_REFS:
                        break

        key_info = self.saved_key_summary()
        runs = self.list_runs()
        return {
            "boards": boards,
            "logos": logos,
            "selected_board_id": sel_board,
            "selected_logo_id": sel_logo,
            "selected_find_ref_id": sel_find_ref,
            "selected_find_all_ref_ids": sel_find_all_refs,
            "has_hidden_defaults": bool(hidden_b),
            "has_hidden_default_logos": bool(hidden_l),
            "has_saved_key": key_info["has_saved_key"],
            "saved_key_hint": key_info["saved_key_hint"],
            "has_env_key": bool(os.environ.get("TYPESAFE_API_KEY", "").strip()),
            "runs": runs,
        }

    def add_board(self, name: str, raw: bytes, fallback_ext: str = ".jpg") -> dict[str, Any]:
        w, h, ext, _ctype = _guess_image_meta(raw, fallback_ext)
        item_id = f"b_{uuid.uuid4().hex[:10]}"
        filename = f"{item_id}{ext}"
        clean_name = Path(str(name or "uploaded_image")).name[:64] or f"{item_id}{ext}"
        with self._lock:
            (self.boards_dir / filename).write_bytes(raw)
            st = self._load_state_unlocked()
            entry = {
                "id": item_id,
                "name": clean_name,
                "filename": filename,
                "width": w,
                "height": h,
                "added_at": datetime.now(timezone.utc).isoformat(),
            }
            st["boards"].insert(0, entry)
            st["selected_board_id"] = item_id
            self._save_state_unlocked(st)
        return {
            "id": item_id,
            "name": clean_name,
            "meta": f"{w}×{h} · Saved",
            "width": w,
            "height": h,
            "is_default": False,
            "url": f"/api/library/image/board/{item_id}",
        }

    def add_logo(
        self,
        name: str,
        raw: bytes,
        fallback_ext: str = ".png",
        *,
        mode: str = "logo",
    ) -> dict[str, Any]:
        w, h, ext, _ctype = _guess_image_meta(raw, fallback_ext)
        item_id = f"l_{uuid.uuid4().hex[:10]}"
        filename = f"{item_id}{ext}"
        clean_name = Path(str(name or "uploaded_logo")).name[:64] or f"{item_id}{ext}"
        active_mode = str(mode or "logo").strip().lower()
        with self._lock:
            (self.logos_dir / filename).write_bytes(raw)
            st = self._load_state_unlocked()
            entry = {
                "id": item_id,
                "name": clean_name,
                "filename": filename,
                "width": w,
                "height": h,
                "added_at": datetime.now(timezone.utc).isoformat(),
            }
            st["logos"].insert(0, entry)
            if active_mode == "find":
                st["selected_find_ref_id"] = item_id
            elif active_mode == "find_all":
                cur_refs = [
                    str(r)
                    for r in (st.get("selected_find_all_ref_ids") or [])
                    if isinstance(r, str) and r
                ]
                if item_id not in cur_refs and len(cur_refs) < MAX_FIND_ALL_REFS:
                    cur_refs.append(item_id)
                st["selected_find_all_ref_ids"] = cur_refs[:MAX_FIND_ALL_REFS]
            else:
                st["selected_logo_id"] = item_id
            self._save_state_unlocked(st)
        return {
            "id": item_id,
            "name": clean_name,
            "meta": f"{w}×{h} · Saved",
            "width": w,
            "height": h,
            "is_default": False,
            "url": f"/api/library/image/logo/{item_id}",
        }

    def select_board(self, item_id: str) -> None:
        if not _is_safe_id(item_id):
            return
        with self._lock:
            st = self._load_state_unlocked()
            st["selected_board_id"] = item_id
            self._save_state_unlocked(st)

    def select_logo(self, item_id: str) -> None:
        if not _is_safe_id(item_id):
            return
        with self._lock:
            st = self._load_state_unlocked()
            st["selected_logo_id"] = item_id
            self._save_state_unlocked(st)

    def select_find_ref(self, item_id: str) -> None:
        """Set or toggle the optional Find One target image ID; passing '' clears it."""
        clean = str(item_id or "").strip()
        if clean and not _is_safe_id(clean):
            return
        with self._lock:
            st = self._load_state_unlocked()
            if not clean or st.get("selected_find_ref_id") == clean:
                st["selected_find_ref_id"] = ""
            else:
                st["selected_find_ref_id"] = clean
            self._save_state_unlocked(st)

    def set_find_all_refs(self, item_ids: list[str]) -> None:
        """Persist up to 6 optional Find All target image IDs (order-preserving, deduplicated)."""
        clean_ids: list[str] = []
        seen: set[str] = set()
        for raw_id in item_ids or []:
            cid = str(raw_id or "").strip()
            if cid and _is_safe_id(cid) and cid not in seen:
                seen.add(cid)
                clean_ids.append(cid)
                if len(clean_ids) >= MAX_FIND_ALL_REFS:
                    break
        with self._lock:
            st = self._load_state_unlocked()
            st["selected_find_all_ref_ids"] = clean_ids
            self._save_state_unlocked(st)

    def remove_board(self, item_id: str) -> None:
        if not _is_safe_id(item_id):
            return
        with self._lock:
            st = self._load_state_unlocked()
            if item_id in (DEFAULT_BOARD_TYPESAFE, DEFAULT_BOARD_TOYS):
                hidden = list(st.get("hidden_defaults") or [])
                if item_id not in hidden:
                    hidden.append(item_id)
                st["hidden_defaults"] = hidden
            else:
                kept = []
                for b in st.get("boards") or []:
                    if b.get("id") == item_id:
                        p = self.boards_dir / str(b.get("filename") or "")
                        if p.is_file():
                            try:
                                p.unlink()
                            except OSError as exc:
                                _LOG.warning("Could not delete board file %s: %s", p, exc)
                    else:
                        kept.append(b)
                st["boards"] = kept
            if st.get("selected_board_id") == item_id:
                st["selected_board_id"] = ""
            self._save_state_unlocked(st)

    def remove_logo(self, item_id: str) -> None:
        if not _is_safe_id(item_id):
            return
        with self._lock:
            st = self._load_state_unlocked()
            if item_id == DEFAULT_LOGO_TYPESAFE:
                hidden = list(st.get("hidden_default_logos") or [])
                if item_id not in hidden:
                    hidden.append(item_id)
                st["hidden_default_logos"] = hidden
            else:
                kept = []
                for lg in st.get("logos") or []:
                    if lg.get("id") == item_id:
                        p = self.logos_dir / str(lg.get("filename") or "")
                        if p.is_file():
                            try:
                                p.unlink()
                            except OSError as exc:
                                _LOG.warning("Could not delete logo file %s: %s", p, exc)
                    else:
                        kept.append(lg)
                st["logos"] = kept
            if st.get("selected_logo_id") == item_id:
                st["selected_logo_id"] = ""
            if st.get("selected_find_ref_id") == item_id:
                st["selected_find_ref_id"] = ""
            cur_all = st.get("selected_find_all_ref_ids") or []
            if isinstance(cur_all, list) and item_id in cur_all:
                st["selected_find_all_ref_ids"] = [r for r in cur_all if r != item_id]
            self._save_state_unlocked(st)

    def restore_defaults(self, kind: str = "all") -> None:
        with self._lock:
            st = self._load_state_unlocked()
            if kind in ("all", "boards"):
                st["hidden_defaults"] = []
                if not st.get("selected_board_id"):
                    st["selected_board_id"] = DEFAULT_BOARD_TYPESAFE
            if kind in ("all", "logos"):
                st["hidden_default_logos"] = []
                if not st.get("selected_logo_id"):
                    st["selected_logo_id"] = DEFAULT_LOGO_TYPESAFE
            self._save_state_unlocked(st)

    def resolve_board_bytes(self, item_id: str) -> tuple[bytes, str, str, str] | None:
        """Return `(raw_bytes, ext, content_type, display_name)` for a board ID."""
        if not _is_safe_id(item_id):
            return None
        if item_id == DEFAULT_BOARD_TYPESAFE and self.default_board_path.is_file():
            return (self.default_board_path.read_bytes(), ".jpg", "image/jpeg", "HZicDELakAAsa1W.jpg")
        if item_id == DEFAULT_BOARD_TOYS and self.toys_board_path.is_file():
            return (self.toys_board_path.read_bytes(), ".jpg", "image/jpeg", "toys_spread.jpg")
        with self._lock:
            st = self._load_state_unlocked()
            match = next((b for b in st.get("boards") or [] if b.get("id") == item_id), None)
        if not match:
            return None
        p = self.boards_dir / str(match["filename"])
        if not p.is_file():
            return None
        raw = p.read_bytes()
        ctype = mimetypes.guess_type(str(p))[0] or "image/jpeg"
        return (raw, p.suffix or ".jpg", ctype, str(match.get("name") or p.name))

    def resolve_logo_bytes(self, item_id: str) -> tuple[bytes, str, str, str] | None:
        """Return `(raw_bytes, ext, content_type, display_name)` for a logo ID."""
        if not _is_safe_id(item_id):
            return None
        if item_id == DEFAULT_LOGO_TYPESAFE and self.default_logo_path.is_file():
            return (self.default_logo_path.read_bytes(), ".png", "image/png", "typesafeLogo.png")
        with self._lock:
            st = self._load_state_unlocked()
            match = next((lg for lg in st.get("logos") or [] if lg.get("id") == item_id), None)
        if not match:
            return None
        p = self.logos_dir / str(match["filename"])
        if not p.is_file():
            return None
        raw = p.read_bytes()
        ctype = mimetypes.guess_type(str(p))[0] or "image/png"
        return (raw, p.suffix or ".png", ctype, str(match.get("name") or p.name))

    # ------------------------------------------------------------------
    # Auto-Recorded Run Replays CRUD
    # ------------------------------------------------------------------
    def save_run(
        self,
        *,
        mode: str,
        query: str,
        board_name: str,
        board_bytes: bytes,
        board_ext: str,
        events: list[dict[str, Any]],
        complete_event: dict[str, Any],
        logo_name: str = "",
        ref_count: int = 0,
        offline: bool = False,
        model: str = "jev-1.16.0",
    ) -> dict[str, Any]:
        ts_slug = time.strftime("%Y%m%d_%H%M%S")
        run_id = f"run_{ts_slug}_{uuid.uuid4().hex[:6]}"
        rdir = self.runs_dir / run_id
        ext = board_ext if board_ext.startswith(".") else f".{board_ext or 'jpg'}"
        board_file = f"board{ext}"
        metrics = complete_event.get("metrics") or {}
        meta: dict[str, Any] = {
            "id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "created_label": time.strftime("%H:%M:%S"),
            "mode": str(mode or "find"),
            "query": str(query or ""),
            "board_name": str(board_name or "image"),
            "logo_name": str(logo_name or ""),
            "ref_count": max(0, int(ref_count or 0)),
            "status": str(complete_event.get("status") or "uncertain"),
            "match_count": int(complete_event.get("match_count") or 0),
            "requests": int(metrics.get("requests") or 0),
            "tokens": int(metrics.get("input_tokens") or 0),
            "cost_usd": float(metrics.get("cost_usd") or 0.0),
            "search_ms": float(complete_event.get("search_ms") or 0.0),
            "offline": bool(offline),
            "model": "offline" if offline else str(model or "jev-1.16.0"),
            "board_file": board_file,
            "board_url": f"/api/runs/{run_id}/board",
        }
        with self._lock:
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / board_file).write_bytes(board_bytes)
            (rdir / "events.json").write_text(json.dumps(events), encoding="utf-8")
            (rdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            self._prune_runs_unlocked()
        return meta

    def _prune_runs_unlocked(self) -> None:
        dirs = sorted(
            (d for d in self.runs_dir.iterdir() if d.is_dir() and (d / "meta.json").is_file()),
            key=lambda p: p.name,
            reverse=True,
        )
        for old in dirs[MAX_SAVED_RUNS:]:
            try:
                shutil.rmtree(old)
            except OSError as exc:
                _LOG.warning("Could not prune old run directory %s: %s", old, exc)

    def list_runs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with self._lock:
            if not self.runs_dir.is_dir():
                return out
            dirs = sorted(
                (d for d in self.runs_dir.iterdir() if d.is_dir() and (d / "meta.json").is_file()),
                key=lambda p: p.name,
                reverse=True,
            )
            for d in dirs[:MAX_SAVED_RUNS]:
                try:
                    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
                    if isinstance(meta, dict) and meta.get("id"):
                        meta.setdefault("board_url", f"/api/runs/{meta['id']}/board")
                        out.append(meta)
                except (OSError, json.JSONDecodeError, ValueError) as exc:
                    _LOG.warning("Skipping unreadable run metadata in %s: %s", d, exc)
                    continue
        return out

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        if not _is_safe_id(run_id) or ":" in run_id:
            return None
        rdir = self.runs_dir / run_id
        meta_p = rdir / "meta.json"
        ev_p = rdir / "events.json"
        if not (meta_p.is_file() and ev_p.is_file()):
            return None
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            events = json.loads(ev_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            _LOG.warning("Could not load saved run %s: %s", run_id, exc)
            return None
        meta.setdefault("board_url", f"/api/runs/{run_id}/board")
        return {"meta": meta, "events": events}

    def get_run_board(self, run_id: str) -> tuple[bytes, str] | None:
        if not _is_safe_id(run_id) or ":" in run_id:
            return None
        rdir = self.runs_dir / run_id
        meta_p = rdir / "meta.json"
        if not meta_p.is_file():
            return None
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            _LOG.warning("Could not load saved run board metadata %s: %s", run_id, exc)
            return None
        bf = rdir / str(meta.get("board_file") or "board.jpg")
        if not bf.is_file():
            return None
        ctype = mimetypes.guess_type(str(bf))[0] or "image/jpeg"
        return bf.read_bytes(), ctype

    def delete_run(self, run_id: str) -> bool:
        if not _is_safe_id(run_id) or ":" in run_id:
            return False
        rdir = self.runs_dir / run_id
        with self._lock:
            if rdir.is_dir():
                try:
                    shutil.rmtree(rdir)
                except OSError as exc:
                    _LOG.warning("Could not delete saved run directory %s: %s", rdir, exc)
                    return False
                return True
        return False
