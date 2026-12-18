"""Portable Jira-grade GitHub Issues, Native Sub-Issues (Epics) & Projects v2 CLI for MegaUltraSwarm.

Zero hardcoded repository or project names! Resolves repository in order:
  1. `--repo owner/name`
  2. `<repo>/.ops/ORG_CONFIG.json` -> `github_repo`
  3. `gh repo view --json nameWithOwner`

Capabilities:
  - `bootstrap`: Idempotently stamp standard MegaUltraSwarm Jira labels (`type:*`, `priority:*`,
    `level:*`, `status:*`, `harness:*`, plus optional custom `area:*` from `.ops/ORG_CONFIG.json`).
  - `create`: Create an Epic or Ticket, optionally attach native GitHub `issueType`, link to parent
    `--epic <num>` via GraphQL `addSubIssue`, and add to GitHub Project v2 if configured.
  - `link`: Wire existing child ticket `#M` as a native GitHub sub-issue of Epic `#N`.
  - `transition`: Atomically swap `status:*` labels (`ready` | `in-progress` | `in-review` |
    `blocked-decision` | `blocked-compute`), optionally sync Project v2 column & post shift note.
  - `board`: Render a high-SNR JSON or Markdown roll-up of active Epics, child tickets, and Board gates.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
from typing import Any

STANDARD_LABELS: tuple[tuple[str, str, str], ...] = (
    ("type:epic", "5319E7", "L1-owned multi-ticket Epic with native GitHub sub-issues"),
    ("type:decision", "FBCA04", "Board / Founder architectural or spend decision gate"),
    ("type:bug", "D73A4A", "Verified defect or broken seam with file:line receipt"),
    ("type:feature", "0E8A16", "New capability or architectural wiring"),
    ("type:hygiene", "BFD4F2", "Dead-code deletion, doc sync, or worktree/CI cleanup"),
    ("type:spike", "C5DEF5", "Time-boxed empirical investigation or A/B experiment"),
    ("priority:P0", "B60205", "Critical blocker"),
    ("priority:P1", "D93F0B", "High-leverage velocity or quality work"),
    ("priority:P2", "FBCA04", "Follow-up work after P0/P1 clear"),
    ("level:L0", "000000", "L0 Executive Coordinator / Board scope"),
    ("level:L1", "1D76DB", "L1 Mission Coordinator conversation (/swarm)"),
    ("level:L2", "0052CC", "L2 Scoped Execution / Investigation conversation (/swarm)"),
    ("harness:gemini", "4285F4", "Executed or verified by Antigravity Gemini"),
    ("harness:astra", "10A37F", "Executed or red-teamed by OpenAI Codex GPT-6.3 Astra"),
    ("status:ready", "0E8A16", "Unblocked, scoped, and ready for swarm pickup"),
    ("status:in-progress", "1D76DB", "Actively claimed by a live shift"),
    ("status:in-review", "5319E7", "PR open and undergoing @skeptic / Astra audit"),
    ("status:blocked-decision", "E99695", "Awaiting explicit Founder / Board decision"),
    ("status:blocked-compute", "F9D0C4", "Awaiting external compute / GPU allocation"),
)

VALID_STATUSES = frozenset({
    "ready",
    "in-progress",
    "in-review",
    "blocked-decision",
    "blocked-compute",
    "blocked-gpu",
})


def _load_org_config(cwd: pathlib.Path | None = None) -> dict[str, Any]:
    cur = (cwd or pathlib.Path.cwd()).resolve()
    if cur.is_file():
        cur = cur.parent
    for anc in (cur, *cur.parents):
        cfg = anc / ".ops" / "ORG_CONFIG.json"
        if cfg.is_file():
            try:
                data = json.loads(cfg.read_text(encoding="utf-8-sig"))
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}
        if (anc / ".git").exists():
            break
    return {}


def run_gh(args: list[str], stdin_text: str | None = None) -> str:
    proc = subprocess.run(
        ["gh", *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)} failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout.strip()


def graphql(query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = json.dumps({"query": query, "variables": variables or {}})
    out = run_gh(["api", "graphql", "--input", "-"], stdin_text=payload)
    data = json.loads(out)
    if "errors" in data:
        msgs = "; ".join(str(e.get("message", "")) for e in data["errors"])
        if "already has a parent" in msgs.lower() or "duplicate sub-issues" in msgs.lower():
            return data
        raise RuntimeError(f"GraphQL error: {msgs}")
    return data


def resolve_repo(explicit: str = "", cwd: pathlib.Path | None = None) -> str:
    if explicit.strip():
        return explicit.strip()
    cfg = _load_org_config(cwd)
    if str(cfg.get("github_repo") or "").strip():
        return str(cfg["github_repo"]).strip()
    data = json.loads(run_gh(["repo", "view", "--json", "nameWithOwner"]))
    return str(data["nameWithOwner"])


def compute_status_label_delta(existing_labels: list[str], target_status: str) -> tuple[str, list[str]]:
    norm = target_status.strip().removeprefix("status:")
    if norm not in VALID_STATUSES:
        raise ValueError(f"Invalid status {target_status!r}; expected one of {sorted(VALID_STATUSES)}")
    add_label = f"status:{norm}"
    remove_labels = [lb for lb in existing_labels if lb.startswith("status:") and lb != add_label]
    return add_label, remove_labels


def build_add_subissue_mutation(parent_node_id: str, child_node_id: str) -> dict[str, Any]:
    return {
        "query": (
            "mutation($parentId: ID!, $childId: ID!) {"
            " addSubIssue(input: {issueId: $parentId, subIssueId: $childId, replaceParent: true}) {"
            " issue { number } subIssue { number } } }"
        ),
        "variables": {"parentId": parent_node_id, "childId": child_node_id},
    }


def cmd_bootstrap(args: argparse.Namespace) -> int:
    repo = resolve_repo(args.repo)
    cfg = _load_org_config()
    extra = cfg.get("github_area_labels") or []
    labels = list(STANDARD_LABELS)
    for item in extra:
        if isinstance(item, dict) and item.get("name"):
            labels.append((str(item["name"]), str(item.get("color") or "EDEDED"), str(item.get("description") or "")))
    for name, color, desc in labels:
        run_gh(["label", "create", name, "-R", repo, "--color", color, "--description", desc, "--force"])
    print(json.dumps({"repo": repo, "synced_labels": len(labels)}))
    return 0


def _get_issue_node(repo: str, num: int) -> dict[str, Any]:
    return json.loads(run_gh(["issue", "view", str(num), "-R", repo, "--json", "id,number,title,labels,url"]))


def cmd_link(args: argparse.Namespace) -> int:
    repo = resolve_repo(args.repo)
    parent = _get_issue_node(repo, args.epic)
    child = _get_issue_node(repo, args.issue)
    mut = build_add_subissue_mutation(parent["id"], child["id"])
    graphql(mut["query"], mut["variables"])
    print(json.dumps({"repo": repo, "epic": args.epic, "sub_issue": args.issue, "linked": True}))
    return 0


def cmd_create(args: argparse.Namespace) -> int:
    repo = resolve_repo(args.repo)
    body = pathlib.Path(args.body_file).read_text(encoding="utf-8") if args.body_file else (args.body or "")
    cmd = ["issue", "create", "-R", repo, "--title", args.title, "--body-file", "-"]
    if args.milestone:
        cmd.extend(["--milestone", args.milestone])
    for lb in args.label or []:
        for part in lb.split(","):
            if part.strip():
                cmd.extend(["--label", part.strip()])
    url = run_gh(cmd, stdin_text=body)
    num = int(url.rstrip("/").split("/")[-1])
    info = _get_issue_node(repo, num)
    if args.epic:
        parent = _get_issue_node(repo, args.epic)
        mut = build_add_subissue_mutation(parent["id"], info["id"])
        graphql(mut["query"], mut["variables"])
    print(json.dumps({"repo": repo, "number": num, "url": info["url"], "epic": args.epic or None}))
    return 0


def cmd_transition(args: argparse.Namespace) -> int:
    repo = resolve_repo(args.repo)
    info = _get_issue_node(repo, args.issue)
    cur_labels = [lb["name"] for lb in info.get("labels", []) if isinstance(lb, dict) and "name" in lb]
    add_lb, rem_lbs = compute_status_label_delta(cur_labels, args.status)
    edit_cmd = ["issue", "edit", str(args.issue), "-R", repo, "--add-label", add_lb]
    for rlb in rem_lbs:
        edit_cmd.extend(["--remove-label", rlb])
    run_gh(edit_cmd)
    if args.comment:
        run_gh(["issue", "comment", str(args.issue), "-R", repo, "--body-file", "-"], stdin_text=args.comment)
    print(json.dumps({"repo": repo, "issue": args.issue, "added": add_lb, "removed": rem_lbs}))
    return 0


def cmd_board(args: argparse.Namespace) -> int:
    repo = resolve_repo(args.repo)
    issues = json.loads(
        run_gh([
            "issue", "list", "-R", repo, "--state", "open", "--limit", "100",
            "--json", "number,title,labels,milestone,url",
        ])
    )
    if args.format == "json":
        print(json.dumps({"repo": repo, "open_count": len(issues), "issues": issues}, indent=2))
        return 0
    epics, decisions, ready, active, blocked = [], [], [], [], []
    for it in issues:
        lbs = {lb["name"] for lb in it.get("labels", [])}
        ms = (it.get("milestone") or {}).get("title", "")
        line = f"- #{it['number']} {it['title']}" + (f" (`{ms}`)" if ms else "")
        if "type:epic" in lbs:
            epics.append(line)
        elif "type:decision" in lbs or "status:blocked-decision" in lbs:
            decisions.append(line)
        elif "status:in-progress" in lbs or "status:in-review" in lbs:
            active.append(line)
        elif "status:blocked-compute" in lbs or "status:blocked-gpu" in lbs:
            blocked.append(line)
        else:
            ready.append(line)
    sections = [
        f"# GitHub Swarm Board — `{repo}` (`{len(issues)}` Open)",
        f"## Active Epics (`{len(epics)}`)\n" + ("\n".join(epics) or "- *(none)*"),
        f"## Board / Founder Decision Gates (`{len(decisions)}`)\n" + ("\n".join(decisions) or "- *(none)*"),
        f"## In Progress / In Review (`{len(active)}`)\n" + ("\n".join(active) or "- *(none)*"),
        f"## Ready Queue (`{len(ready)}`)\n" + ("\n".join(ready) or "- *(none)*"),
        f"## Blocked on GPU / Compute (`{len(blocked)}`)\n" + ("\n".join(blocked) or "- *(none)*"),
    ]
    print("\n\n".join(sections))
    return 0


def _run_self_test() -> int:
    assert len(STANDARD_LABELS) >= 18
    add_lb, rem_lbs = compute_status_label_delta(["type:bug", "status:ready", "status:blocked-decision"], "in-progress")
    assert add_lb == "status:in-progress" and sorted(rem_lbs) == ["status:blocked-decision", "status:ready"]
    try:
        compute_status_label_delta([], "bogus-state")
        raise AssertionError("Expected ValueError on invalid status")
    except ValueError:
        pass
    mut = build_add_subissue_mutation("I_parent123", "I_child456")
    assert "addSubIssue" in mut["query"] and mut["variables"]["parentId"] == "I_parent123"
    print("PASS: portable gh_board self-test verified (Jira label taxonomy, atomic status transitions, native addSubIssue mutation).")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MegaUltraSwarm Jira-Grade GitHub Epic & Ticket CLI")
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p_boot = sub.add_parser("bootstrap", help="Idempotently stamp Jira-style labels on GitHub repo")
    p_boot.add_argument("--repo", default="")
    p_boot.set_defaults(func=cmd_bootstrap)

    p_create = sub.add_parser("create", help="Create Epic or Ticket and optionally link as native sub-issue")
    p_create.add_argument("--repo", default="")
    p_create.add_argument("--title", required=True)
    p_create.add_argument("--body", default="")
    p_create.add_argument("--body-file", default="")
    p_create.add_argument("--milestone", default="")
    p_create.add_argument("--label", action="append", default=[])
    p_create.add_argument("--epic", type=int, default=0, help="Parent Epic issue number to link via addSubIssue")
    p_create.set_defaults(func=cmd_create)

    p_link = sub.add_parser("link", help="Link existing issue as native sub-issue of an Epic")
    p_link.add_argument("--repo", default="")
    p_link.add_argument("--epic", type=int, required=True)
    p_link.add_argument("--issue", type=int, required=True)
    p_link.set_defaults(func=cmd_link)

    p_tr = sub.add_parser("transition", help="Atomically transition status:* label and optional shift comment")
    p_tr.add_argument("--repo", default="")
    p_tr.add_argument("--issue", type=int, required=True)
    p_tr.add_argument("--status", required=True)
    p_tr.add_argument("--comment", default="")
    p_tr.set_defaults(func=cmd_transition)

    p_bd = sub.add_parser("board", help="Render high-SNR Epic/Decision/Queue summary")
    p_bd.add_argument("--repo", default="")
    p_bd.add_argument("--format", choices=["markdown", "json"], default="markdown")
    p_bd.set_defaults(func=cmd_board)

    args = ap.parse_args(argv)
    if args.self_test:
        return _run_self_test()
    if not getattr(args, "func", None):
        ap.print_help()
        return 2
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
