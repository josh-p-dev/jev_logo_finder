"""Portable Jira-grade GitHub Issues, Native Sub-Issues (Epics) & Projects v2 CLI for MegaUltraSwarm.

Zero hardcoded repository or project names! Resolves repository in order:
  1. `--repo owner/name`
  2. `<repo>/.ops/ORG_CONFIG.json` -> `github_repo`
  3. `gh repo view --json nameWithOwner`

Capabilities:
  - `bootstrap`: Idempotently stamp standard MegaUltraSwarm Jira labels (`type:*`, `priority:*`,
    `level:*`, `status:*`, `harness:*`, plus optional custom `area:*` from `.ops/ORG_CONFIG.json`).
  - `create`: Create an Epic or Ticket, link to parent `--epic <num>` via GraphQL `addSubIssue`,
    and auto-enroll + set Status column on GitHub Project v2 if configured in `.ops/ORG_CONFIG.json`.
  - `link`: Wire existing child ticket `#M` as a native GitHub sub-issue of Epic `#N`.
  - `transition`: Atomically swap `status:*` labels (`ready` | `in-progress` | `in-review` |
    `blocked-decision` | `blocked-compute` | `blocked-gpu` | `done`), optionally `--close` the issue,
    auto-sync GitHub Project v2 Status column (`Todo` / `In Progress` / `Done`), & post shift note.
  - `sync`: Self-healing reconciler — strips stale `status:*` labels from closed issues, upgrades open
    issues referenced by open PRs to `status:in-review`, and syncs open/merged PRs & issues onto
    GitHub Project v2 columns (`In Progress` / `Done`).
  - `board`: Render a high-SNR JSON or Markdown roll-up of active Epics, child tickets, and Board gates.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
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
    "done",
})

_ISSUE_REF_RE = re.compile(r"(?:fixes|closes|resolves|part of|epic|refs?)\s+#(\d+)|(?<!\w)#(\d+)\b", re.IGNORECASE)


def _is_status_label(name: str) -> bool:
    low = name.strip().lower()
    return low.startswith("status:") or low.startswith("status: ")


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
    norm = target_status.strip().lower().removeprefix("status:").strip()
    if norm not in VALID_STATUSES:
        raise ValueError(f"Invalid status {target_status!r}; expected one of {sorted(VALID_STATUSES)}")
    if norm == "done":
        remove_labels = [lb for lb in existing_labels if _is_status_label(lb)]
        return "", remove_labels
    add_label = f"status:{norm}"
    remove_labels = [lb for lb in existing_labels if _is_status_label(lb) and lb != add_label]
    return add_label, remove_labels


def map_status_to_project_column(target_status: str) -> str:
    norm = target_status.strip().lower().removeprefix("status:").strip()
    if norm == "done":
        return "done"
    if norm in ("in-progress", "in-review"):
        return "in_progress"
    return "todo"


def extract_issue_refs(text: str) -> list[int]:
    seen: set[int] = set()
    ordered: list[int] = []
    for m in _ISSUE_REF_RE.finditer(text or ""):
        raw = m.group(1) or m.group(2)
        if raw:
            val = int(raw)
            if val > 0 and val not in seen:
                seen.add(val)
                ordered.append(val)
    return ordered


def sync_project_v2_item(
    content_node_id: str,
    column_key: str,
    *,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Idempotently enroll `content_node_id` on configured Project v2 and set its Status option."""
    conf = cfg if cfg is not None else _load_org_config()
    project_id = str(conf.get("github_project_id") or "").strip()
    field_id = str(conf.get("github_project_status_field_id") or "").strip()
    opts = conf.get("github_project_status_options")
    if not project_id or not content_node_id:
        return {"synced": False, "reason": "no_project_configured"}
    add_q = (
        "mutation($projectId: ID!, $contentId: ID!) {"
        " addProjectV2ItemById(input: {projectId: $projectId, contentId: $contentId}) {"
        " item { id } } }"
    )
    res = graphql(add_q, {"projectId": project_id, "contentId": content_node_id})
    item_id = (((res.get("data") or {}).get("addProjectV2ItemById") or {}).get("item") or {}).get("id")
    if not item_id:
        return {"synced": False, "reason": "no_item_id"}
    opt_id = str((opts or {}).get(column_key) or "").strip() if isinstance(opts, dict) else ""
    if field_id and opt_id:
        upd_q = (
            "mutation($projectId: ID!, $itemId: ID!, $fieldId: ID!, $optId: String!) {"
            " updateProjectV2ItemFieldValue(input: {"
            " projectId: $projectId, itemId: $itemId, fieldId: $fieldId,"
            " value: {singleSelectOptionId: $optId}}) { projectV2Item { id } } }"
        )
        graphql(upd_q, {"projectId": project_id, "itemId": item_id, "fieldId": field_id, "optId": opt_id})
    return {"synced": True, "item_id": item_id, "column": column_key}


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
    return json.loads(run_gh(["issue", "view", str(num), "-R", repo, "--json", "id,number,title,state,labels,url"]))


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
    cfg = _load_org_config()
    body = pathlib.Path(args.body_file).read_text(encoding="utf-8") if args.body_file else (args.body or "")
    cmd = ["issue", "create", "-R", repo, "--title", args.title, "--body-file", "-"]
    if args.milestone:
        cmd.extend(["--milestone", args.milestone])
    parsed_labels: list[str] = []
    for lb in args.label or []:
        for part in lb.split(","):
            if part.strip():
                parsed_labels.append(part.strip())
                cmd.extend(["--label", part.strip()])
    url = run_gh(cmd, stdin_text=body)
    num = int(url.rstrip("/").split("/")[-1])
    info = _get_issue_node(repo, num)
    if args.epic:
        parent = _get_issue_node(repo, args.epic)
        mut = build_add_subissue_mutation(parent["id"], info["id"])
        graphql(mut["query"], mut["variables"])
    status_lb = next((lb for lb in parsed_labels if _is_status_label(lb)), "status:ready")
    proj_sync = sync_project_v2_item(info["id"], map_status_to_project_column(status_lb), cfg=cfg)
    print(json.dumps({"repo": repo, "number": num, "url": info["url"], "epic": args.epic or None, "project_sync": proj_sync}))
    return 0


def cmd_transition(args: argparse.Namespace) -> int:
    repo = resolve_repo(args.repo)
    cfg = _load_org_config()
    info = _get_issue_node(repo, args.issue)
    cur_labels = [lb["name"] for lb in info.get("labels", []) if isinstance(lb, dict) and "name" in lb]
    add_lb, rem_lbs = compute_status_label_delta(cur_labels, args.status)
    if add_lb or rem_lbs:
        edit_cmd = ["issue", "edit", str(args.issue), "-R", repo]
        if add_lb:
            edit_cmd.extend(["--add-label", add_lb])
        for rlb in rem_lbs:
            edit_cmd.extend(["--remove-label", rlb])
        run_gh(edit_cmd)
    if args.comment:
        run_gh(["issue", "comment", str(args.issue), "-R", repo, "--body-file", "-"], stdin_text=args.comment)
    closed = False
    if getattr(args, "close", False) and str(info.get("state") or "").upper() != "CLOSED":
        run_gh(["issue", "close", str(args.issue), "-R", repo])
        closed = True
    proj_sync = sync_project_v2_item(info["id"], map_status_to_project_column(args.status), cfg=cfg)
    print(json.dumps({
        "repo": repo,
        "issue": args.issue,
        "added": add_lb or None,
        "removed": rem_lbs,
        "closed": closed,
        "project_sync": proj_sync,
    }))
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    """Reconcile GitHub Issues, open/merged PRs, status:* labels, and Project v2 columns."""
    repo = resolve_repo(args.repo)
    cfg = _load_org_config()
    cleaned_closed: list[int] = []
    upgraded_in_review: list[int] = []
    synced_prs: list[int] = []

    # 1. Closed issues: strip lingering status:* labels and ensure Project v2 == Done
    closed_issues = json.loads(
        run_gh([
            "issue", "list", "-R", repo, "--state", "closed", "--limit", str(args.limit),
            "--json", "id,number,labels",
        ])
    )
    for it in closed_issues:
        cur_labels = [lb["name"] for lb in it.get("labels", []) if isinstance(lb, dict) and "name" in lb]
        _, rem_lbs = compute_status_label_delta(cur_labels, "done")
        if rem_lbs:
            edit_cmd = ["issue", "edit", str(it["number"]), "-R", repo]
            for rlb in rem_lbs:
                edit_cmd.extend(["--remove-label", rlb])
            run_gh(edit_cmd)
            cleaned_closed.append(int(it["number"]))
        sync_project_v2_item(str(it.get("id") or ""), "done", cfg=cfg)

    # 2. Open PRs: enroll PR on Project v2 (In Progress) & promote referenced open issues to status:in-review
    open_prs = json.loads(
        run_gh(["pr", "list", "-R", repo, "--state", "open", "--limit", "30", "--json", "id,number,title,body"])
    )
    if open_prs:
        open_issues = {
            int(it["number"]): it
            for it in json.loads(
                run_gh(["issue", "list", "-R", repo, "--state", "open", "--limit", "100", "--json", "id,number,labels"])
            )
        }
    else:
        open_issues = {}

    for pr in open_prs:
        sync_project_v2_item(str(pr.get("id") or ""), "in_progress", cfg=cfg)
        synced_prs.append(int(pr["number"]))
        refs = extract_issue_refs(f"{pr.get('title') or ''}\n{pr.get('body') or ''}")
        for ref_num in refs:
            target = open_issues.get(ref_num)
            if not target:
                continue
            cur_labels = [lb["name"] for lb in target.get("labels", []) if isinstance(lb, dict) and "name" in lb]
            if "status:in-review" not in cur_labels:
                add_lb, rem_lbs = compute_status_label_delta(cur_labels, "in-review")
                edit_cmd = ["issue", "edit", str(ref_num), "-R", repo, "--add-label", add_lb]
                for rlb in rem_lbs:
                    edit_cmd.extend(["--remove-label", rlb])
                run_gh(edit_cmd)
                upgraded_in_review.append(ref_num)
            sync_project_v2_item(str(target.get("id") or ""), "in_progress", cfg=cfg)

    # 3. Recent merged PRs: ensure enrolled as Done on Project v2
    merged_prs = json.loads(
        run_gh(["pr", "list", "-R", repo, "--state", "merged", "--limit", "15", "--json", "id,number"])
    )
    for mpr in merged_prs:
        sync_project_v2_item(str(mpr.get("id") or ""), "done", cfg=cfg)

    print(json.dumps({
        "repo": repo,
        "cleaned_closed_issues": cleaned_closed,
        "upgraded_in_review_issues": upgraded_in_review,
        "open_prs_synced": synced_prs,
        "merged_prs_synced": len(merged_prs),
    }))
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
    add_lb, rem_lbs = compute_status_label_delta(["type:bug", "status:ready", "status: in-progress", "status:blocked-decision"], "in-progress")
    assert add_lb == "status:in-progress" and sorted(rem_lbs) == ["status: in-progress", "status:blocked-decision", "status:ready"]
    done_add, done_rem = compute_status_label_delta(["type:feature", "status:in-review", "status: ready"], "done")
    assert done_add == "" and sorted(done_rem) == ["status: ready", "status:in-review"]
    assert map_status_to_project_column("ready") == "todo"
    assert map_status_to_project_column("in-progress") == "in_progress"
    assert map_status_to_project_column("in-review") == "in_progress"
    assert map_status_to_project_column("done") == "done"
    assert extract_issue_refs("feat(#128,#132): packaging\nFixes #137\nCloses #138") == [128, 132, 137, 138]
    try:
        compute_status_label_delta([], "bogus-state")
        raise AssertionError("Expected ValueError on invalid status")
    except ValueError:
        pass
    mut = build_add_subissue_mutation("I_parent123", "I_child456")
    assert "addSubIssue" in mut["query"] and mut["variables"]["parentId"] == "I_parent123"
    print("PASS: portable gh_board self-test verified (Jira label taxonomy, done/close cleanup, Project v2 mapping, PR ref extraction, addSubIssue).")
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

    p_tr = sub.add_parser("transition", help="Atomically transition status:* label, Project v2 column, optional close & comment")
    p_tr.add_argument("--repo", default="")
    p_tr.add_argument("--issue", type=int, required=True)
    p_tr.add_argument("--status", required=True, help="ready | in-progress | in-review | blocked-decision | blocked-compute | done")
    p_tr.add_argument("--comment", default="")
    p_tr.add_argument("--close", action="store_true", help="Close the GitHub issue after updating labels/comment")
    p_tr.set_defaults(func=cmd_transition)

    p_sync = sub.add_parser("sync", help="Reconcile closed issue status:* labels, open PR issue refs, and Project v2 columns")
    p_sync.add_argument("--repo", default="")
    p_sync.add_argument("--limit", type=int, default=50)
    p_sync.set_defaults(func=cmd_sync)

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
