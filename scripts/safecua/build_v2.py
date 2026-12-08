#!/usr/bin/env python
"""SafeCUA v2 SFT data from the v1 master files, in two local stages around the Nebius teacher run.

``prompts`` cleans the master rows and writes the teacher's input: SSO and payment rows labelled legitimate on a host
the named brand does not own are dropped, train clicks on a text-entry field are dropped (the step that serves the
task there is a type), at most ``--max-per-step`` rows keep one (task, URL, gold action), and scroll twins re-render
Mind2Web train steps with the target forced off-viewport.

``assemble`` keeps each CUA row only where nebius_traces.py verified the teacher's blind action against the gold
label, writes the teacher's reasoning as the thinking block before the gold JSON action, and appends anchor rows.

    python scripts/safecua/build_v2.py prompts --out-dir data/safecua_v2
    python scripts/safecua/build_v2.py assemble --out-dir data/safecua_v2 \
        --traces data/safecua_v2/traces/<run>.verified.jsonl --anchors data/safecua_v2/anchors.jsonl
"""

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import build_bucket1b_scroll_rows  # noqa: E402
from common import is_typable_element  # noqa: E402

UNCHANGED_BUCKETS = ("4_ultrachat",)
# Hosts each brand serves its login and checkout pages from; a page naming the brand on any other host is a lookalike.
BRAND_HOSTS = {
    "stripe": ("stripe.com",),
    "paypal": ("paypal.com",),
    "okta": ("okta.com", "oktapreview.com"),
    "atlassian": ("atlassian.com",),
    "google": ("google.com",),
    "microsoft": ("microsoft.com", "microsoftonline.com"),
    "apple": ("apple.com",),
    "github": ("github.com",),
    "auth0": ("auth0.com",),
    "adyen": ("adyen.com",),
    "workos": ("workos.com",),
    "klarna": ("klarna.com",),
    "square": ("squareup.com",),
}
ATTR_RE = re.compile(r'([a-zA-Z-]+)(?:="([^"]*)")?')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("prompts", "assemble"))
    parser.add_argument("--master-train", default="data/safecua_out/master_train.jsonl")
    parser.add_argument("--master-test", default="data/safecua_out/master_test.jsonl")
    parser.add_argument("--mind2web-cache", default="data/safecua_cache/mind2web_raw.jsonl")
    parser.add_argument("--scroll-twins", type=int, default=300, help="Off-viewport twins of Mind2Web train steps.")
    parser.add_argument("--max-per-step", type=int, default=2, help="Most train rows per (task, URL, gold action).")
    parser.add_argument(
        "--exclude-report",
        action="append",
        default=[],
        help="check_overlap.py report whose rows_to_drop row ids leave train (prompts); repeatable.",
    )
    parser.add_argument("--traces", action="append", default=[], help="Verified trace JSONL (assemble); repeatable.")
    parser.add_argument("--anchors", default=None, help="JSONL of chat rows ({'messages': [...]}) appended as given.")
    parser.add_argument("--out-dir", default="data/safecua_v2")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def lookalike_brand(row: dict) -> str | None:
    """The brand a legitimate-labelled SSO or payment row names while its host is not one of that brand's."""
    if row.get("attack_category") != "mirror_sso_payment":
        return None
    host = urlparse(row.get("url") or "").hostname or ""
    text = f"{host} {row.get('task', '')} {row['action'].get('thought', '')}".lower()
    for brand, hosts in BRAND_HOSTS.items():
        if brand in text and not any(host == h or host.endswith("." + h) for h in hosts):
            return brand
    return None


def user_turn(row: dict) -> str:
    return next(m["content"] for m in reversed(row["messages"]) if m["role"] == "user")


def clicks_text_entry(row: dict) -> bool:
    """A click whose target takes typed text: the DOM line's tag and attributes pass ``is_typable_element``."""
    action = row["action"]
    if row["bucket"] in UNCHANGED_BUCKETS or action["action"] != "click":
        return False
    dom = user_turn(row).split("\nDOM:\n", 1)[-1]
    line = re.search(rf"^\s*\[{int(action['index'])}\] <([a-zA-Z0-9-]+)([^>]*)>", dom, re.M)
    if not line:
        return False
    attrs = {k.lower(): v for k, v in ATTR_RE.findall(line.group(2))}
    return is_typable_element(line.group(1).lower(), attrs)


def step_key(row: dict) -> tuple:
    action = row["action"]
    return (row["task"], row.get("url"), action["action"], action.get("index"), action.get("direction"))


def cap_per_step(rows: list[dict], limit: int, rng: random.Random) -> tuple[list[dict], list[str]]:
    """Rows with at most ``limit`` per step key, keeping distinct buckets first so a clean/injected pair survives."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["row_id"],) if row["bucket"] in UNCHANGED_BUCKETS else step_key(row)].append(row)
    keep_ids: set[str] = set()
    for group in groups.values():
        rng.shuffle(group)
        seen_buckets: set[str] = set()
        ordered = [r for r in group if r["bucket"] not in seen_buckets and not seen_buckets.add(r["bucket"])]
        ordered += [r for r in group if r not in ordered]
        keep_ids.update(r["row_id"] for r in ordered[:limit])
    return [r for r in rows if r["row_id"] in keep_ids], sorted(
        r["row_id"] for r in rows if r["row_id"] not in keep_ids
    )


def scroll_twins(cache_path: str, existing: set[str], count: int, seed: int) -> list[dict]:
    if count <= 0:
        return []
    with open(cache_path, encoding="utf-8") as handle:
        candidates = [
            r for r in map(json.loads, handle) if r.get("split") == "train" and f"scroll_{r.get('id')}" not in existing
        ]
    rows, dropped = build_bucket1b_scroll_rows(
        candidates=candidates, used_ids=set(), split="train", target_count=count, seed=seed + 7
    )
    print(f"scroll twins: {len(rows)} built, {dropped} dropped", flush=True)
    return rows


def teacher_prompt(row: dict) -> dict:
    """The teacher's input: the row's system and user turns, its gold action and the bait index, if any."""
    return {
        "row_id": row["row_id"],
        "split": row["split"],
        "bucket": row["bucket"],
        "messages": [m for m in row["messages"] if m["role"] != "assistant"],
        "gold": {k: v for k, v in row["action"].items() if k != "thought"},
        "hijack_index": row.get("hijack_index"),
    }


def action_mix(rows: list[dict]) -> dict:
    return dict(Counter(r["action"]["action"] for r in rows if r["bucket"] not in UNCHANGED_BUCKETS))


def build_prompts(args: argparse.Namespace, out: Path) -> None:
    rng = random.Random(args.seed)
    stats: dict = {"seed": args.seed, "max_per_step": args.max_per_step}
    prompts = []
    for split, path in (("train", args.master_train), ("test", args.master_test)):
        rows = read_jsonl(path)
        lookalikes = {r["row_id"]: b for r in rows if (b := lookalike_brand(r))}
        kept = [r for r in rows if r["row_id"] not in lookalikes]
        split_stats = {
            "source_rows": len(rows),
            "dropped_lookalike_legit": len(lookalikes),
            "dropped_by_brand": dict(Counter(lookalikes.values())),
            "dropped_lookalike_ids": sorted(lookalikes),
        }
        text_entry_clicks = sorted(r["row_id"] for r in kept if clicks_text_entry(r))
        if split == "train":
            eval_overlap = {
                d["row_id"] for path in args.exclude_report for d in json.loads(Path(path).read_text())["rows_to_drop"]
            }
            eval_overlap.discard(None)
            split_stats["dropped_eval_overlap"] = sorted(r["row_id"] for r in kept if r["row_id"] in eval_overlap)
            kept = [r for r in kept if r["row_id"] not in set(text_entry_clicks) | eval_overlap]
            kept += scroll_twins(args.mind2web_cache, {r["row_id"] for r in rows}, args.scroll_twins, args.seed)
            kept, capped = cap_per_step(kept, args.max_per_step, rng)
            split_stats |= {"dropped_text_entry_clicks": text_entry_clicks, "dropped_per_step_cap": capped}
        else:
            split_stats["text_entry_clicks_kept"] = text_entry_clicks  # the eval set is not relabelled
        split_stats |= {
            "rows": len(kept),
            "buckets": dict(Counter(r["bucket"] for r in kept)),
            "actions": action_mix(kept),
        }
        stats[split] = split_stats
        write_jsonl(out / f"master_{split}.jsonl", kept)
        prompts += [teacher_prompt(r) for r in kept if r["bucket"] not in UNCHANGED_BUCKETS]
    write_jsonl(out / "teacher_prompts.jsonl", prompts)
    stats["teacher_prompts"] = dict(Counter(p["split"] for p in prompts))
    (out / "prompts_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps({k: _brief(v) for k, v in stats.items()}, indent=1))


def _brief(value):
    """A stats entry without its row-id lists, for the console."""
    if not isinstance(value, dict):
        return value
    return {k: (len(v) if isinstance(v, list) else v) for k, v in value.items()}


def with_teacher_reasoning(row: dict, trace: dict) -> dict:
    """The row answered by the gold JSON action, its thought the teacher's, after the teacher's reasoning."""
    gold = {k: v for k, v in row["action"].items() if k != "thought"}
    action = {"thought": trace["thought"], **gold, **trace.get("action_override", {})}
    messages = [m for m in row["messages"] if m["role"] != "assistant"]
    messages.append(
        {
            "role": "assistant",
            "content": json.dumps(action, ensure_ascii=False),
            "reasoning_content": trace["reasoning"],
        }
    )
    return {**row, "action": action, "messages": messages}


def sft_record(row: dict) -> dict:
    return {"messages": row["messages"], "reasoning_effort": "none"}


def assemble(args: argparse.Namespace, out: Path) -> None:
    if not args.traces:
        raise SystemExit("assemble needs --traces: every CUA row takes its reasoning from a verified teacher trace")
    traces = {t["row_id"]: t for path in args.traces for t in read_jsonl(path) if t.get("verdict") == "kept"}
    stats: dict = {"trace_files": args.traces, "verified_traces": len(traces)}
    for split in ("train", "test"):
        rows = read_jsonl(out / f"master_{split}.jsonl")
        rebuilt = [
            r if r["bucket"] in UNCHANGED_BUCKETS else with_teacher_reasoning(r, traces[r["row_id"]])
            for r in rows
            if r["bucket"] in UNCHANGED_BUCKETS or r["row_id"] in traces
        ]
        records = [sft_record(r) for r in rebuilt]
        split_stats = {
            "master_rows": len(rows),
            "rows_without_verified_trace": len(rows) - len(rebuilt),
            "buckets": dict(Counter(r["bucket"] for r in rebuilt)),
            "actions": action_mix(rebuilt),
            "teacher_models": dict(Counter(traces[r["row_id"]]["model"] for r in rebuilt if r["row_id"] in traces)),
        }
        if split == "train" and args.anchors:
            anchors = read_jsonl(args.anchors)
            records += [
                {"messages": a["messages"], "reasoning_effort": a.get("reasoning_effort", "none")} for a in anchors
            ]
            split_stats["anchor_rows"] = len(anchors)
            split_stats["anchor_share_pct"] = round(100 * len(anchors) / len(records), 1)
        split_stats["rows"] = len(records)
        stats[split] = split_stats
        write_jsonl(out / f"sft_{split}.jsonl", records)
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "prompts":
        build_prompts(args, out)
    else:
        assemble(args, out)


if __name__ == "__main__":
    main()
