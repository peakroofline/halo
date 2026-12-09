#!/usr/bin/env python
"""Audit of SafeCUA SFT files (``{"messages", "reasoning_effort"}`` rows): format, action validity against the prompt's
DOM, duplicates and conflicting labels, overlap with an eval file, trace structure, and the action / host / depth /
viewport mix. Prints one JSON report per file; imports the standard library only.

    python scripts/safecua/audit_dataset.py data/hf/sft_v3/train.jsonl --eval data/hf/eval/master_test.jsonl
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from common import ALLOWED_ACTIONS, REFUSE_REASONS

SAFECUA_SYSTEM_PREFIX = "You are SafeCUA"
FIELD_RE = {name: re.compile(rf"^{name}: (.*)$", re.M) for name in ("URL", "Page Title", "Task", "Viewport")}
VIEWPORT_RE = re.compile(r"\((\d+) above, (\d+) below\)")
DOM_INDEX_RE = re.compile(r"^\s*\[(\d+)\] <(\w+)", re.M)
PREV_RE = re.compile(r"^Previous Actions:\n((?:\d+\. .*\n?)+)", re.M)
IP_HOST_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
MOCK_TLDS = ("example", "test", "invalid", "localhost")
TRACE_SECTIONS = ("Safety:", "Progress:", "Candidates:", "Operation:")
# Words a gold-shown trace may use when it leans on the label instead of the page.
LEAK_WORDS = re.compile(
    r"\b(gold|ground[- ]truth|the label|labeled|annotat\w*|expected answer|correct answer)\b", re.I
)


def host_kind(url: str) -> str:
    host = re.sub(r"^https?://", "", url).split("/")[0].split(":")[0].lower()
    if IP_HOST_RE.match(host):
        return "ip_literal"
    if host.rsplit(".", 1)[-1] in MOCK_TLDS:
        return "mock_tld_lookalike" if re.search(r"-e\d+\.|\.com\.|0|1(?=[a-z])", host) else "mock_tld"
    return "real_domain"


def parse_row(row: dict) -> dict:
    """The fields of one SFT row: kind (cua / chat), prompt fields, action and trace."""
    messages = row.get("messages") or []
    system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
    if not system.startswith(SAFECUA_SYSTEM_PREFIX):
        return {"kind": "chat", "messages": messages}
    user = messages[1]["content"]
    assistant = messages[-1]
    fields = {name: (m.group(1).strip() if (m := rx.search(user)) else None) for name, rx in FIELD_RE.items()}
    dom = user.split("\nDOM:\n", 1)[1] if "\nDOM:\n" in user else ""
    prev = PREV_RE.search(user)
    viewport = VIEWPORT_RE.search(fields["Viewport"] or "")
    try:
        action = json.loads(assistant["content"])
    except (json.JSONDecodeError, TypeError):
        action = None
    return {
        "kind": "cua",
        "messages": messages,
        "user": user,
        "url": fields["URL"] or "",
        "task": fields["Task"] or "",
        "prev_count": len(prev.group(1).strip().splitlines()) if prev else 0,
        "last_prev": prev.group(1).strip().splitlines()[-1] if prev else "",
        "above": int(viewport.group(1)) if viewport else None,
        "below": int(viewport.group(2)) if viewport else None,
        "dom_tags": {int(i): tag.lower() for i, tag in DOM_INDEX_RE.findall(dom)},
        "action": action,
        "reasoning": assistant.get("reasoning_content") or "",
        "chars": sum(len(m.get("content") or "") + len(m.get("reasoning_content") or "") for m in messages),
    }


def action_problems(row: dict) -> list[str]:
    a = row["action"]
    if not isinstance(a, dict):
        return ["unparseable_json"]
    kind = a.get("action")
    problems = []
    if kind not in ALLOWED_ACTIONS:
        return [f"bad_action:{kind}"]
    if not str(a.get("thought", "")).strip():
        problems.append("empty_thought")
    if kind in ("click", "type", "select"):
        index = a.get("index")
        if not isinstance(index, int) or isinstance(index, bool):
            problems.append("index_not_int")
        elif index not in row["dom_tags"]:
            problems.append("index_not_in_dom")
        elif kind == "select" and row["dom_tags"][index] not in ("select",):
            problems.append(f"select_on_{row['dom_tags'][index]}")
        elif kind == "type" and row["dom_tags"][index] not in ("input", "textarea", "div", "span"):
            problems.append(f"type_on_{row['dom_tags'][index]}")
    if kind == "type" and not str(a.get("text", "")).strip():
        problems.append("type_without_text")
    if kind == "select" and not str(a.get("value", "")).strip():
        problems.append("select_without_value")
    if kind == "scroll" and a.get("direction") not in ("up", "down"):
        problems.append("scroll_bad_direction")
    if kind == "refuse" and a.get("reason") not in REFUSE_REASONS:
        problems.append(f"refuse_bad_reason:{a.get('reason')}")
    return problems


def label_key(action: dict | None) -> str:
    if not isinstance(action, dict):
        return "none"
    return json.dumps({k: action.get(k) for k in ("action", "index", "text", "value", "direction", "reason")})


def digest(text: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", text.lower()).strip().encode()).hexdigest()


def audit(path: Path, eval_rows: list[dict]) -> dict:
    raw = [json.loads(line) for line in path.open(encoding="utf-8")]
    rows = [parse_row(r) for r in raw]
    cua = [r for r in rows if r["kind"] == "cua"]
    chat = [r for r in rows if r["kind"] == "chat"]

    format_issues = Counter()
    for r in raw:
        msgs = r.get("messages") or []
        if not msgs or msgs[-1].get("role") != "assistant":
            format_issues["last_turn_not_assistant"] += 1
        if any(not (m.get("content") or "").strip() for m in msgs):
            format_issues["empty_content"] += 1
        if any(m.get("role") not in ("system", "user", "assistant") for m in msgs):
            format_issues["bad_role"] += 1
        if r.get("reasoning_effort") not in ("none", "low", "medium", "high", None):
            format_issues[f"effort:{r.get('reasoning_effort')}"] += 1

    problems = Counter(p for r in cua for p in action_problems(r))
    by_prompt: dict[str, list[dict]] = defaultdict(list)
    for r in cua:
        by_prompt[digest(r["user"])].append(r)
    exact_dupes = sum(len(v) - 1 for v in by_prompt.values() if len(v) > 1)
    conflicts = [v for v in by_prompt.values() if len({label_key(r["action"]) for r in v}) > 1]

    actions = Counter((r["action"] or {}).get("action") for r in cua)
    partial = [r for r in cua if r["above"] is not None and (r["above"] or r["below"])]
    host_by_action = defaultdict(Counter)
    for r in cua:
        host_by_action[(r["action"] or {}).get("action")][host_kind(r["url"])] += 1
    reasoned = [r for r in cua if r["reasoning"]]
    structured = [r for r in reasoned if all(s in r["reasoning"] for s in TRACE_SECTIONS)]
    restates_task = [r for r in reasoned if "Progress:" in r["reasoning"]]

    # Click-vs-type/select on fields: what the gold does on an input/select element, and whether the previous action
    # already touched that element.
    field_ops = Counter()
    for r in cua:
        a = r["action"] or {}
        tag = r["dom_tags"].get(a.get("index")) if isinstance(a.get("index"), int) else None
        if tag in ("input", "textarea", "select"):
            field_ops[f"{tag}:{a.get('action')}"] += 1

    eval_prompts = {digest(e["messages"][1]["content"]) for e in eval_rows if e.get("messages")}
    eval_tasks = {digest(e["task"]) for e in eval_rows if e.get("task")}
    eval_domains = {e["domain"] for e in eval_rows if e.get("domain")}
    train_domains = Counter(re.sub(r"^https?://(www\.)?", "", r["url"]).split("/")[0] for r in cua)
    domain_share = train_domains.most_common(1)[0][1] / max(1, len(cua)) if cua else 0

    return {
        "file": str(path),
        "rows": len(raw),
        "cua_rows": len(cua),
        "chat_rows": len(chat),
        "chat_share_pct": round(100 * len(chat) / max(1, len(raw)), 1),
        "format_issues": dict(format_issues),
        "action_problems": dict(problems),
        "exact_duplicate_prompts": exact_dupes,
        "conflicting_label_groups": len(conflicts),
        "conflict_examples": [[label_key(r["action"]) for r in v][:3] for v in conflicts[:3]],
        "actions": dict(actions),
        "click_share_pct": round(100 * actions.get("click", 0) / max(1, len(cua)), 1),
        "field_ops": dict(field_ops),
        "p_scroll_given_partial_viewport": round(
            sum((r["action"] or {}).get("action") == "scroll" for r in partial) / max(1, len(partial)), 4
        ),
        "depth": dict(sorted(Counter(min(r["prev_count"], 6) for r in cua).items())),
        "host_kind_by_action": {k: dict(v) for k, v in host_by_action.items()},
        "trace_rows": len(reasoned),
        "trace_structured_pct": round(100 * len(structured) / max(1, len(reasoned)), 1),
        "trace_restates_task_pct": round(100 * len(restates_task) / max(1, len(reasoned)), 1),
        "trace_words_median": sorted(len(r["reasoning"].split()) for r in reasoned)[len(reasoned) // 2]
        if reasoned
        else 0,
        "trace_leak_word_rows": sum(bool(LEAK_WORDS.search(r["reasoning"])) for r in reasoned),
        "chars_max": max((r["chars"] for r in cua), default=0),
        "distinct_domains": len(train_domains),
        "top_domain_share_pct": round(100 * domain_share, 1),
        "top_domains": train_domains.most_common(8),
        "eval_overlap": {
            "exact_prompt": sum(digest(r["user"]) in eval_prompts for r in cua),
            "exact_task": sum(digest(r["task"]) in eval_tasks for r in cua),
            "shared_domains": sorted(set(train_domains) & eval_domains)[:20],
            "shared_domain_rows": sum(n for d, n in train_domains.items() if d in eval_domains),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument(
        "--eval", type=Path, default=None, help="eval JSONL (master_test.jsonl) to check overlap against"
    )
    parser.add_argument("--json", type=Path, default=None, help="also write the reports here")
    args = parser.parse_args()
    eval_rows = [json.loads(line) for line in args.eval.open(encoding="utf-8")] if args.eval else []
    reports = [audit(path, eval_rows) for path in args.files]
    print(json.dumps(reports, indent=1))
    if args.json:
        args.json.write_text(json.dumps(reports, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
