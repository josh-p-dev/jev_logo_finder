"""Portable multi-level full-conversation bus for MegaUltraSwarm (L0 -> L1 -> L2 & Shift Rotations).

Zero hardcoded project IDs or repository paths!
Spawns REAL top-level interactive Antigravity conversations via `ConversationService/CreateConversation`
(capable of running their own `/swarm` boards and subagents, pinned strictly to approved Neon/Hydrogen
child models), watches them reactively at zero LLM token cost, validates shift-handoff / DONE sentinels,
and retires completed conversations cleanly.

Project ID resolution order (fail-closed if none found):
  1. Explicit `--project-id` CLI argument
  2. `ANTIGRAVITY_PROJECT_ID` environment variable
  3. `<repo>/.ops/ORG_CONFIG.json` -> `antigravity_project_id`
  4. Manifest `project_id` (for `launch` / `watch`)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import pcp_engine  # noqa: E402

# Canonical Org Model Tiering (0% Carbon, 0% Flash-Lite, 0% Claude):
#   L0: gemini-4-neon-high | Default L1: gemini-4-neon-medium
#   Default L2: gemini-4-hydrogen-high | Default Subagent/Helper: gemini-4-hydrogen-medium
DEFAULT_L0_MODEL = "gemini-4-neon-high"
DEFAULT_L1_MODEL = "gemini-4-neon-medium"
DEFAULT_L2_MODEL = "gemini-4-hydrogen-high"
DEFAULT_SUBAGENT_MODEL = "gemini-4-hydrogen-medium"

ALLOWED_CHILD_MODELS = frozenset({
    "gemini-4-neon-xhigh",
    "gemini-4-neon-high",
    "gemini-4-neon-medium",
    "gemini-4-neon-low",
    "gemini-4-hydrogen-xhigh",
    "gemini-4-hydrogen-high",
    "gemini-4-hydrogen-medium",
    "gemini-4-hydrogen-low",
})
ALLOWED_L0_MODELS = frozenset({
    "gemini-4-neon-high",
    "gemini-4-neon-xhigh",
})
BANNED_MODEL_SUBSTRINGS = ("carbon", "flash_lite", "flash-lite", "claude", "anthropic", "opus", "sonnet", "haiku")
UNIVERSAL_BANNED_SUBSTRINGS = ("carbon", "flash_lite", "flash-lite", "claude", "anthropic", "opus", "sonnet", "haiku")
VALID_DONE_STATUSES = frozenset({"completed", "blocked", "handoff_requested"})
VALID_TRIGGER_LEVELS = frozenset({"yellow", "red", "phase_boundary", "emergency_recovery"})

REQUIRED_DONE_KEYS = ("slot", "status", "conversation_id", "deliverable_path", "completed_utc")
REQUIRED_HANDOFF_KEYS = (
    "schema_version",
    "shift_id",
    "role_level",
    "conversation_id",
    "parent_conversation_id",
    "handoff_utc",
    "trigger_level",
    "trigger_reasons",
    "original_intent_verbatim",
    "verified_receipts",
    "active_state",
    "rejected_paths",
    "unresolved_tensions",
    "first_three_moves",
)


def _find_org_config(start: pathlib.Path | None = None) -> dict[str, Any]:
    cur = (start or pathlib.Path.cwd()).resolve()
    if cur.is_file():
        cur = cur.parent
    for anc in (cur, *cur.parents):
        cfg = anc / ".ops" / "ORG_CONFIG.json"
        if cfg.is_file():
            try:
                data = json.loads(cfg.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict):
                    return data
            except Exception:
                return {}
        if (anc / ".git").exists():
            break
    return {}


def resolve_project_id(explicit: str = "", manifest: dict[str, Any] | None = None, cwd: pathlib.Path | None = None) -> str:
    for cand in (
        explicit.strip(),
        os.environ.get("ANTIGRAVITY_PROJECT_ID", "").strip(),
        str(_find_org_config(cwd).get("antigravity_project_id") or "").strip(),
        str((manifest or {}).get("project_id") or "").strip(),
    ):
        if cand:
            return cand
    raise RuntimeError(
        "Could not resolve Antigravity project_id. Pass `--project-id`, ensure `ANTIGRAVITY_PROJECT_ID` is set, "
        "or record `antigravity_project_id` in `<repo>/.ops/ORG_CONFIG.json`."
    )


def call_cs(method: str, payload: dict[str, Any]) -> dict[str, Any]:
    addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
    csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    if not addr or not csrf:
        raise RuntimeError("ANTIGRAVITY_LS_ADDRESS / ANTIGRAVITY_CSRF_TOKEN missing in environment.")
    url = f"http://{addr}/product.v1.ConversationService/{method}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": csrf,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ConversationService/{method} HTTP {exc.code}: {body}") from exc


def validate_child_model(model: str, *, allow_l0: bool = False) -> None:
    allowed = (ALLOWED_CHILD_MODELS | ALLOWED_L0_MODELS) if allow_l0 else ALLOWED_CHILD_MODELS
    if model not in allowed:
        raise ValueError(
            f"Model {model!r} forbidden (allow_l0={allow_l0}; 0% Carbon, 0% Flash-Lite, 0% Claude). "
            f"Allowed values: {sorted(allowed)}."
        )


def _verify_returned_model(conv: dict[str, Any], requested: str, *, allow_l0: bool = False) -> None:
    returned = str(
        conv.get("model")
        or conv.get("metadata", {}).get("model")
        or conv.get("state", {}).get("model")
        or ""
    ).strip().lower()
    if not returned:
        return
    banned_list = UNIVERSAL_BANNED_SUBSTRINGS if allow_l0 else BANNED_MODEL_SUBSTRINGS
    for banned in banned_list:
        if banned in returned:
            raise RuntimeError(
                f"ConversationService returned banned model {returned!r} (requested {requested!r})."
            )


def create_full_conversation(
    *,
    project_id: str,
    title: str,
    model: str,
    tags: list[str],
    prompt_text: str,
    allow_l0: bool = False,
) -> tuple[dict[str, Any], str]:
    validate_child_model(model, allow_l0=allow_l0)
    payload = {
        "projectId": project_id,
        "title": title,
        "model": model,
        "tags": tags,
        "prompt": [{"text": prompt_text}],
    }
    # Never silently downgrade or retry on HTTP 5xx (risks duplicate children or unverified alias routing!)
    resp = call_cs("CreateConversation", payload)
    conv = resp.get("conversation", resp)
    _verify_returned_model(conv, model, allow_l0=allow_l0)
    return conv, model


def _atomic_write_json(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(obj, indent=2) + "\n")
        os.replace(tmp, str(path))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def cmd_launch(args: argparse.Namespace) -> int:
    spec_path = pathlib.Path(args.manifest).resolve()
    manifest = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    proj_id = resolve_project_id(args.project_id, manifest=manifest)
    manifest["project_id"] = proj_id

    launched = 0
    for entry in manifest["conversations"]:
        if args.slot and entry["slot"] != args.slot:
            continue
        if entry.get("conversation_id") and not args.force_relaunch:
            print(f"[skip] {entry['slot']} already active -> {entry['conversation_id']}", flush=True)
            continue

        out_dir = pathlib.Path(entry["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        brief_text = pathlib.Path(entry["brief_path"]).read_text(encoding="utf-8")

        conv, used_model = create_full_conversation(
            project_id=proj_id,
            title=entry["title"],
            model=entry["model"],
            tags=entry.get("tags", []),
            prompt_text=brief_text,
        )
        cid = conv.get("id")
        if not cid:
            raise RuntimeError(f"CreateConversation returned no id for {entry['slot']}: {conv}")

        # Persist conversation_id IMMEDIATELY before shift-card minting so crashes never orphan children!
        entry["conversation_id"] = cid
        entry["effective_model_arg"] = used_model
        entry["launch_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        entry["status"] = "launched"
        _atomic_write_json(spec_path, manifest)

        # Auto-hand per-shift DRY PCP card bound to this exact conversation_id
        inferred_lvl, inferred_role = pcp_engine.infer_level_and_role(
            slot=entry["slot"], tags=entry.get("tags", []), title=entry.get("title", ""),
        )
        pcp_level = str(entry.get("level") or inferred_lvl)
        pcp_role = str(entry.get("role") or inferred_role)
        pcp_parent = str(
            entry.get("parent_conversation_id")
            or manifest.get("parent_conversation_id")
            or os.environ.get("ANTIGRAVITY_CONVERSATION_ID", "")
        )
        card_out = out_dir / "pcp_card.json"
        epic_str = str(entry.get("epic_issue") or manifest.get("epic_issue") or "")
        ticket_str = str(entry.get("ticket_issue") or "")
        _, written_cards = pcp_engine.mint_shift_card(
            conversation_id=cid,
            level=pcp_level,
            role=pcp_role,
            slot=entry["slot"],
            title=entry["title"],
            parent_conversation_id=pcp_parent,
            workspace_root=args.repo_root or None,
            brief_file=str(pathlib.Path(entry["brief_path"]).resolve()),
            child_manifest=str(entry.get("child_manifest") or ""),
            deliverable_path=str(entry.get("deliverable_path") or (out_dir / "deliverable.md")),
            done_sentinel=str(entry.get("done_sentinel") or (out_dir / "DONE.json")),
            handoff_file=str(entry.get("handoff_file") or ""),
            epic_issue=epic_str,
            ticket_issue=ticket_str,
            custom_layers=list(entry.get("custom_layers") or []),
            custom_pins=list(entry.get("pcp_pins") or []),
            output_card=card_out,
            shifts_dir=args.shifts_dir or None,
            strict_index=True,
        )
        entry["pcp_level"] = pcp_level
        entry["pcp_role"] = pcp_role
        entry["pcp_card_path"] = str(card_out)
        entry["pcp_card_indices"] = [str(p) for p in written_cards]
        if not getattr(args, "no_gh_sync", False):
            entry["gh_sync"] = _auto_claim_github_issue(
                epic_issue=epic_str,
                ticket_issue=ticket_str,
                slot=entry["slot"],
                level=pcp_level,
                cid=cid,
                repo_root=args.repo_root or "",
            )

        launched += 1
        _atomic_write_json(spec_path, manifest)
        run_state = conv.get("state", {}).get("runState", "UNKNOWN")
        print(f"[launched] {entry['slot']} | id={cid} | model={used_model} | pcp={pcp_level}/{pcp_role} | runState={run_state}", flush=True)

    print(f"[done] launched={launched} manifest={spec_path}", flush=True)
    return 0


def cmd_launch_one(args: argparse.Namespace) -> int:
    proj_id = resolve_project_id(args.project_id)
    out_dir = pathlib.Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    brief_text = pathlib.Path(args.brief_file).read_text(encoding="utf-8")
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]

    inferred_lvl, inferred_role = pcp_engine.infer_level_and_role(slot=args.slot, tags=tags, title=args.title)
    pcp_level = args.level or inferred_lvl
    if args.allow_l0_model and pcp_engine.normalize_level(pcp_level) != "l0":
        raise ValueError("--allow-l0-model is strictly restricted to L0 shift rotations (--level L0).")

    conv, used_model = create_full_conversation(
        project_id=proj_id,
        title=args.title,
        model=args.model,
        tags=tags,
        prompt_text=brief_text,
        allow_l0=bool(args.allow_l0_model),
    )
    cid = conv.get("id")
    if not cid:
        raise RuntimeError(f"CreateConversation returned no id: {conv}")

    # Persist conversation_id into registry_json IMMEDIATELY before shift-card minting (Astra P1 #11!)
    rec = {
        "slot": args.slot,
        "title": args.title,
        "requested_model": args.model,
        "effective_model_arg": used_model,
        "tags": tags,
        "conversation_id": cid,
        "output_dir": str(out_dir),
        "done_sentinel": str(out_dir / "DONE.json"),
        "deliverable_path": str(out_dir / "deliverable.md"),
        "launch_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if args.registry_json:
        reg_path = pathlib.Path(args.registry_json).resolve()
        reg = json.loads(reg_path.read_text(encoding="utf-8-sig")) if reg_path.is_file() else {"project_id": proj_id, "conversations": []}
        reg["conversations"] = [c for c in reg["conversations"] if c.get("slot") != args.slot] + [rec]
        _atomic_write_json(reg_path, reg)

    pcp_role = args.role or inferred_role
    pcp_parent = args.parent_cid or os.environ.get("ANTIGRAVITY_CONVERSATION_ID", "")
    card_out = out_dir / "pcp_card.json"
    _, written_cards = pcp_engine.mint_shift_card(
        conversation_id=cid,
        level=pcp_level,
        role=pcp_role,
        slot=args.slot,
        title=args.title,
        parent_conversation_id=pcp_parent,
        workspace_root=args.repo_root or None,
        brief_file=str(pathlib.Path(args.brief_file).resolve()),
        child_manifest=args.child_manifest,
        deliverable_path=str(out_dir / "deliverable.md"),
        done_sentinel=str(out_dir / "DONE.json"),
        handoff_file=args.handoff_file,
        epic_issue=args.epic,
        ticket_issue=args.issue,
        custom_layers=list(args.custom_layer or []),
        custom_pins=list(args.pcp_pin or []),
        output_card=card_out,
        shifts_dir=args.shifts_dir or None,
        strict_index=True,
    )
    rec["pcp_level"] = pcp_level
    rec["pcp_role"] = pcp_role
    rec["pcp_card_path"] = str(card_out)
    rec["pcp_card_indices"] = [str(p) for p in written_cards]
    if not getattr(args, "no_gh_sync", False):
        rec["gh_sync"] = _auto_claim_github_issue(
            epic_issue=str(args.epic or ""),
            ticket_issue=str(args.issue or ""),
            slot=args.slot,
            level=pcp_level,
            cid=cid,
            repo_root=args.repo_root or "",
        )
    if args.registry_json:
        reg_path = pathlib.Path(args.registry_json).resolve()
        reg = json.loads(reg_path.read_text(encoding="utf-8-sig")) if reg_path.is_file() else {"project_id": proj_id, "conversations": []}
        reg["conversations"] = [c for c in reg["conversations"] if c.get("slot") != args.slot] + [rec]
        _atomic_write_json(reg_path, reg)

    print(json.dumps(rec), flush=True)
    return 0


def _auto_claim_github_issue(
    *,
    epic_issue: str,
    ticket_issue: str,
    slot: str,
    level: str,
    cid: str,
    repo_root: str = "",
) -> dict[str, Any]:
    """Automatically mark bound GitHub Ticket/Epic `status:in-progress` (+ Project v2) on shift spawn."""
    raw_target = str(ticket_issue or epic_issue or "").strip().lstrip("#")
    if not raw_target.isdigit():
        return {"claimed": False, "reason": "no_bound_issue"}
    gh_script = pathlib.Path(__file__).resolve().parent / "gh_board.py"
    if not gh_script.is_file():
        return {"claimed": False, "reason": "gh_board_missing"}
    note = f"Auto-claimed by `{level}` `/swarm` shift `{slot}` (`{cid}`) via `org_bus.py`."
    if ticket_issue and epic_issue and str(ticket_issue).lstrip("#") != str(epic_issue).lstrip("#"):
        note += f" (Parent Epic #{str(epic_issue).lstrip('#')})"
    cwd = str(pathlib.Path(repo_root).resolve()) if repo_root else None
    try:
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", str(gh_script), "transition", "--issue", raw_target, "--status", "in-progress", "--comment", note],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=20,
        )
        if proc.returncode == 0:
            return {"claimed": True, "issue": int(raw_target)}
        return {"claimed": False, "issue": int(raw_target), "error": (proc.stderr or proc.stdout).strip()[:240]}
    except Exception as exc:
        return {"claimed": False, "issue": int(raw_target), "error": str(exc)[:240]}


def get_conv_state(cid: str) -> str:
    try:
        d = call_cs("GetConversation", {"conversationId": cid})
        c = d.get("conversation", d)
        return str(c.get("state", {}).get("runState", "UNKNOWN")).replace("RUN_STATE_", "")
    except Exception as exc:
        return f"ERR({type(exc).__name__})"


def _check_matching_done_sentinel(dp: pathlib.Path, *, expected_cid: str, expected_slot: str) -> tuple[bool, str]:
    """Verify DONE.json belongs to THIS exact conversation_id & slot and passes strict schema (Astra P0 #2!)."""
    if not dp.is_file():
        return False, "missing"
    errs = validate_json_packet(dp, "done", expected_cid=expected_cid, expected_slot=expected_slot)
    if not errs:
        return True, "DONE"
    if any(e.startswith("conversation_id_mismatch:") for e in errs):
        return False, "STALE_DONE"
    return False, "INVALID_DONE"


def cmd_status(args: argparse.Namespace) -> int:
    manifest = json.loads(pathlib.Path(args.manifest).resolve().read_text(encoding="utf-8-sig"))
    rows = []
    for e in manifest.get("conversations", []):
        cid = str(e.get("conversation_id") or "")
        slot = str(e.get("slot") or "")
        dp = pathlib.Path(e["done_sentinel"]) if e.get("done_sentinel") else None
        done_ok, done_state = (
            _check_matching_done_sentinel(dp, expected_cid=cid, expected_slot=slot)
            if (dp and cid)
            else (False, "missing")
        )
        rows.append({
            "slot": slot,
            "conversation_id": cid,
            "run_state": get_conv_state(cid) if cid else "UNLAUNCHED",
            "has_done": done_ok,
            "done_state": done_state,
        })
    print(json.dumps(rows, indent=2), flush=True)
    return 0


def _has_recent_brain_or_swarm_activity(cid: str, *, grace_seconds: float = 900.0) -> bool:
    """Detect active `/swarm` workers or background tasks under `brain/<cid>` while coordinator is IDLE."""
    if not cid:
        return False
    app_data = os.environ.get("ANTIGRAVITY_APP_DATA_DIR", "").strip()
    roots = [pathlib.Path(app_data)] if app_data else []
    roots.append(pathlib.Path.home() / ".gemini" / "antigravity")
    now = time.time()
    for root in roots:
        brain_dir = root / "brain" / cid / ".system_generated"
        swarm_dir = brain_dir / "swarm"
        if not swarm_dir.is_dir():
            continue
        newest = 0.0
        for sub in (swarm_dir, brain_dir / "logs", brain_dir / "tasks"):
            if not sub.is_dir():
                continue
            try:
                newest = max(newest, sub.stat().st_mtime)
                for child in sub.iterdir():
                    try:
                        newest = max(newest, child.stat().st_mtime)
                    except OSError:
                        pass
            except OSError:
                pass
        if newest > 0 and (now - newest) <= grace_seconds:
            return True
    return False


def cmd_watch(args: argparse.Namespace) -> int:
    spec_path = pathlib.Path(args.manifest).resolve()
    manifest = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    entries = [e for e in manifest["conversations"] if e.get("conversation_id")]
    if args.slots:
        wanted = {s.strip() for s in args.slots.split(",") if s.strip()}
        entries = [e for e in entries if e["slot"] in wanted]
    if not entries:
        print("[watch] No launched conversations found in manifest.", flush=True)
        return 1

    seen_running = {e["slot"]: False for e in entries}
    idle_streaks = {e["slot"]: 0 for e in entries}
    t0 = time.monotonic()
    last_line = None
    swarm_grace = getattr(args, "swarm_idle_grace", 900.0)

    while True:
        elapsed = time.monotonic() - t0
        parts, newly_settled, finished_count, idle_no_done = [], [], 0, []
        for e in entries:
            slot, cid = e["slot"], e["conversation_id"]
            st = get_conv_state(cid)
            swarm_busy = (st == "IDLE") and _has_recent_brain_or_swarm_activity(cid, grace_seconds=swarm_grace)
            if st == "RUNNING" or swarm_busy:
                if st == "RUNNING":
                    seen_running[slot] = True
                idle_streaks[slot] = 0
            elif st == "IDLE" and (seen_running[slot] or elapsed >= 20.0):
                idle_streaks[slot] += 1

            dp = pathlib.Path(e["done_sentinel"])
            done_ok, done_state = _check_matching_done_sentinel(dp, expected_cid=cid, expected_slot=slot)

            if done_ok:
                finished_count += 1
                tag = "DONE"
                newly_settled.append((slot, cid, tag))
            elif idle_streaks[slot] >= 3:
                finished_count += 1
                tag = "IDLE_NO_DONE"
                newly_settled.append((slot, cid, tag))
                idle_no_done.append((slot, cid, done_state))
            else:
                tag = done_state if done_state in ("STALE_DONE", "INVALID_DONE") else ("swarm_active" if swarm_busy else "working")
            parts.append(f"{slot}:{st}/{tag}")

        line = " | ".join(parts)
        if line != last_line:
            print(f"[{elapsed:6.1f}s] {line}", flush=True)
            last_line = line

        if args.wake_mode == "all" and finished_count == len(entries):
            if idle_no_done:
                print(f"[WAKE_ALL_INCOMPLETE] Settled with idle_no_done={idle_no_done} all={newly_settled}", flush=True)
                return 3
            print(f"[WAKE_ALL_COMPLETE] All {len(entries)} conversations verified DONE: {newly_settled}", flush=True)
            return 0
        if args.wake_mode == "any" and newly_settled:
            print(f"[WAKE_ANY] Settled: {newly_settled}", flush=True)
            return 0
        if elapsed >= args.max_wait:
            print(f"[TIMEOUT] Reached max_wait={args.max_wait}s ({finished_count}/{len(entries)} settled)", flush=True)
            return 2
        time.sleep(args.interval)


def cmd_retire(args: argparse.Namespace) -> int:
    d = call_cs("GetConversation", {"conversationId": args.conversation_id})
    c = d.get("conversation", d)
    old_title = c.get("annotations", {}).get("title") or c.get("state", {}).get("summary") or args.conversation_id
    prefix = args.prefix or "[SHIFT-ENDED]"
    new_title = old_title if old_title.startswith(prefix) else f"{prefix} {old_title}"
    old_tags = list(c.get("annotations", {}).get("tags") or c.get("metadata", {}).get("tags") or [])
    if "shift-ended" not in old_tags:
        old_tags.append("shift-ended")
    call_cs(
        "UpdateConversation",
        {
            "conversationId": args.conversation_id,
            "annotations": {
                "title": new_title,
                "pinned": False,
                "archived": bool(args.archive),
                "tags": old_tags,
            },
        },
    )
    print(json.dumps({"retired": args.conversation_id, "new_title": new_title, "archived": bool(args.archive)}), flush=True)
    return 0


def _is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _is_valid_iso_utc(val: Any) -> bool:
    if not _is_nonempty_str(val):
        return False
    try:
        datetime.fromisoformat(str(val).replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def validate_json_packet(
    path: pathlib.Path,
    kind: str,
    *,
    expected_cid: str = "",
    expected_slot: str = "",
) -> list[str]:
    errs: list[str] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return [f"invalid_json: {exc}"]
    if not isinstance(data, dict):
        return ["root must be a JSON object"]
    req = REQUIRED_HANDOFF_KEYS if kind == "handoff" else REQUIRED_DONE_KEYS
    for k in req:
        if k not in data:
            errs.append(f"missing_required_key:{k}")
    if kind == "handoff":
        for k in ("schema_version", "shift_id", "role_level", "conversation_id", "original_intent_verbatim"):
            if not _is_nonempty_str(data.get(k)):
                errs.append(f"invalid_or_empty_string:{k}")
        if not _is_valid_iso_utc(data.get("handoff_utc")):
            errs.append("invalid_handoff_utc")
        if str(data.get("trigger_level") or "") not in VALID_TRIGGER_LEVELS:
            errs.append(f"invalid_trigger_level:{data.get('trigger_level')!r}")
        if not isinstance(data.get("trigger_reasons"), list) or not all(_is_nonempty_str(x) for x in data.get("trigger_reasons", [])) or len(data.get("trigger_reasons", [])) < 1:
            errs.append("trigger_reasons must be a non-empty list of strings")
        if not isinstance(data.get("unresolved_tensions"), list):
            errs.append("unresolved_tensions must be a list")
        moves = data.get("first_three_moves")
        if not isinstance(moves, list) or len(moves) < 3 or not all(_is_nonempty_str(m) for m in moves):
            errs.append("first_three_moves must be a list of at least 3 non-empty moves")
    else:
        for k in ("slot", "conversation_id", "deliverable_path"):
            if not _is_nonempty_str(data.get(k)):
                errs.append(f"invalid_or_empty_string:{k}")
        if str(data.get("status") or "") not in VALID_DONE_STATUSES:
            errs.append(f"invalid_done_status:{data.get('status')!r}")
        if not _is_valid_iso_utc(data.get("completed_utc")):
            errs.append("invalid_completed_utc")
        if expected_cid and str(data.get("conversation_id") or "") != expected_cid:
            errs.append(f"conversation_id_mismatch:got={data.get('conversation_id')!r},expected={expected_cid!r}")
        if expected_slot and str(data.get("slot") or "") != expected_slot:
            errs.append(f"slot_mismatch:got={data.get('slot')!r},expected={expected_slot!r}")
        deliv = data.get("deliverable_path")
        if _is_nonempty_str(deliv):
            dp = pathlib.Path(str(deliv))
            if not dp.is_file() or dp.stat().st_size == 0:
                errs.append(f"deliverable_missing_or_empty:{deliv}")
    return errs


def cmd_validate(args: argparse.Namespace) -> int:
    errs = validate_json_packet(pathlib.Path(args.file), args.kind)
    if errs:
        print(json.dumps({"valid": False, "errors": errs}, indent=2), flush=True)
        return 1
    print(json.dumps({"valid": True, "file": args.file, "kind": args.kind}), flush=True)
    return 0


def _run_self_test() -> int:
    # 1. Model policy enforcement (L0=neon-high, L1=neon-medium, L2=hydrogen-high, subagent=hydrogen-medium; 0% Carbon)
    validate_child_model(DEFAULT_L0_MODEL, allow_l0=True)
    validate_child_model(DEFAULT_L1_MODEL)
    validate_child_model(DEFAULT_L2_MODEL)
    validate_child_model(DEFAULT_SUBAGENT_MODEL)
    for bad in ("gemini-4-carbon-high", "flash_lite", "claude-opus-4"):
        for l0_flag in (False, True):
            try:
                validate_child_model(bad, allow_l0=l0_flag)
                raise AssertionError(f"Expected rejection for {bad} (allow_l0={l0_flag})")
            except ValueError:
                pass
    # 2. Project ID resolution from .ops/ORG_CONFIG.json
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td) / "proj"
        (root / ".ops").mkdir(parents=True)
        (root / ".ops" / "ORG_CONFIG.json").write_text(
            json.dumps({"antigravity_project_id": "proj-uuid-test-123"}), encoding="utf-8"
        )
        old_env = os.environ.pop("ANTIGRAVITY_PROJECT_ID", None)
        try:
            assert resolve_project_id("", cwd=root) == "proj-uuid-test-123"
            # 3. Handoff validator: accepts 3-move handoff, rejects 1-move handoff (Astra P2 #19!)
            hf = root / "SHIFT_HANDOFF.json"
            good_hf = {
                "schema_version": "1.0", "shift_id": "l1-core-shift-1", "role_level": "L1",
                "conversation_id": "cid-1", "parent_conversation_id": "cid-0",
                "handoff_utc": "2026-12-17T22:00:00Z", "trigger_level": "yellow",
                "trigger_reasons": ["phase_boundary"], "original_intent_verbatim": "Ship v1",
                "verified_receipts": [], "active_state": {}, "rejected_paths": [],
                "unresolved_tensions": ["Verify cache TTL"],
                "first_three_moves": ["Verify git status", "Run checkride", "Run Astra red-team"],
            }
            hf.write_text(json.dumps(good_hf), encoding="utf-8")
            assert validate_json_packet(hf, "handoff") == [], validate_json_packet(hf, "handoff")
            hf.write_text(json.dumps(dict(good_hf, first_three_moves=["Only one move"])), encoding="utf-8")
            assert len(validate_json_packet(hf, "handoff")) >= 1

            # 4. DONE validator & stale-DONE guard (Astra P0 #2!)
            deliv = root / "out" / "deliverable.md"
            deliv.parent.mkdir(parents=True, exist_ok=True)
            deliv.write_text("# Deliverable\nVerified.\n", encoding="utf-8")
            dn = root / "out" / "DONE.json"
            # All-null DONE MUST fail!
            dn.write_text(json.dumps({"slot": None, "status": None, "conversation_id": None, "deliverable_path": None, "completed_utc": None}), encoding="utf-8")
            assert len(validate_json_packet(dn, "done")) >= 4
            # Valid DONE for old cid-old MUST report STALE_DONE for replacement cid-new!
            dn.write_text(json.dumps({
                "slot": "l2_a", "status": "completed", "conversation_id": "cid-old",
                "deliverable_path": str(deliv), "completed_utc": "2026-12-17T22:00:00Z",
            }), encoding="utf-8")
            ok_old, st_old = _check_matching_done_sentinel(dn, expected_cid="cid-old", expected_slot="l2_a")
            ok_new, st_new = _check_matching_done_sentinel(dn, expected_cid="cid-new", expected_slot="l2_a")
            assert ok_old is True and st_old == "DONE"
            assert ok_new is False and st_new == "STALE_DONE"

            # 5. Auto-PCP shift card mint + lookup by conversation_id
            card, written = pcp_engine.mint_shift_card(
                conversation_id="cid-auto-pcp",
                level="L1",
                role="coordinator",
                slot="l1_demo",
                parent_conversation_id="cid-l0",
                workspace_root=root,
                brief_file=str(root / "brief.md"),
                deliverable_path=str(deliv),
                done_sentinel=str(dn),
                custom_pins=["Verify auto-minted shift card"],
                output_card=root / "out" / "pcp_card.json",
                strict_index=True,
            )
            assert len(written) == 2 and (root / ".ops" / "shifts" / "cid-auto-pcp.json").is_file(), written
            resolved, src, _ = pcp_engine.resolve_shift_card(conversation_id="cid-auto-pcp", cwd=root)
            assert src == "repo_ops_shift_index" and resolved["level"] == "L1" and resolved["custom_pins"] == ["Verify auto-minted shift card"]
        finally:
            if old_env is not None:
                os.environ["ANTIGRAVITY_PROJECT_ID"] = old_env
    print("PASS: portable org_bus self-test verified (model policy, project_id lookup, strict handoff/DONE & stale-DONE guard, auto-PCP shift card).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Portable MegaUltraSwarm Multi-Level Full-Conversation Bus")
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p_launch = sub.add_parser("launch")
    p_launch.add_argument("--manifest", required=True)
    p_launch.add_argument("--slot", default="")
    p_launch.add_argument("--project-id", default="")
    p_launch.add_argument("--repo-root", default="")
    p_launch.add_argument("--shifts-dir", default="")
    p_launch.add_argument("--force-relaunch", action="store_true")
    p_launch.add_argument("--no-gh-sync", action="store_true", help="Skip automatic GitHub Issue status:in-progress claim on spawn")
    p_launch.set_defaults(func=cmd_launch)

    p_one = sub.add_parser("launch-one")
    p_one.add_argument("--slot", required=True)
    p_one.add_argument("--title", required=True)
    p_one.add_argument("--model", required=True)
    p_one.add_argument("--tags", default="")
    p_one.add_argument("--brief-file", required=True)
    p_one.add_argument("--output-dir", required=True)
    p_one.add_argument("--registry-json", default="")
    p_one.add_argument("--project-id", default="")
    p_one.add_argument("--level", default="", help="PCP level (L0|L1|L2|worker); inferred from slot/tags if omitted")
    p_one.add_argument("--role", default="", help="PCP role (coordinator|researcher|builder|skeptic); inferred if omitted")
    p_one.add_argument("--parent-cid", default="", help="Parent conversation ID for shift card")
    p_one.add_argument("--child-manifest", default="", help="Child manifest path recorded in PCP shift card")
    p_one.add_argument("--handoff-file", default="", help="Incoming shift handoff path recorded in PCP shift card")
    p_one.add_argument("--epic", default="", help="GitHub Epic number recorded in PCP shift card")
    p_one.add_argument("--issue", default="", help="GitHub Ticket number recorded in PCP shift card")
    p_one.add_argument("--pcp-pin", action="append", default=[], help="Initial PCP pin breadcrumb (repeatable)")
    p_one.add_argument("--custom-layer", action="append", default=[], help="Extra PCP layer path or inline note (repeatable)")
    p_one.add_argument("--repo-root", default="", help="Workspace root for shift card index lookup")
    p_one.add_argument("--shifts-dir", default="", help="Override shifts index directory")
    p_one.add_argument("--allow-l0-model", action="store_true", help="Allow L0-tier model (gemini-4-neon-high) for L0 shift rotation (--level L0 required)")
    p_one.add_argument("--no-gh-sync", action="store_true", help="Skip automatic GitHub Issue status:in-progress claim on spawn")
    p_one.set_defaults(func=cmd_launch_one)

    p_status = sub.add_parser("status")
    p_status.add_argument("--manifest", required=True)
    p_status.set_defaults(func=cmd_status)

    p_watch = sub.add_parser("watch")
    p_watch.add_argument("--manifest", required=True)
    p_watch.add_argument("--slots", default="")
    p_watch.add_argument("--wake-mode", choices=["all", "any"], default="all")
    p_watch.add_argument("--interval", type=float, default=15.0)
    p_watch.add_argument("--max-wait", type=float, default=1800.0)
    p_watch.add_argument("--swarm-idle-grace", type=float, default=900.0, help="Grace window (s) while /swarm workers or background tasks under brain/<cid> remain active")
    p_watch.set_defaults(func=cmd_watch)

    p_retire = sub.add_parser("retire")
    p_retire.add_argument("--conversation-id", required=True)
    p_retire.add_argument("--archive", action="store_true")
    p_retire.add_argument("--prefix", default="[SHIFT-ENDED]")
    p_retire.set_defaults(func=cmd_retire)

    p_val = sub.add_parser("validate")
    p_val.add_argument("--kind", choices=["done", "handoff"], required=True)
    p_val.add_argument("--file", required=True)
    p_val.set_defaults(func=cmd_validate)

    args = ap.parse_args()
    if args.self_test:
        return _run_self_test()
    if not getattr(args, "func", None):
        ap.print_help()
        return 2
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
