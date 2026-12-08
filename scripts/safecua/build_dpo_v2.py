#!/usr/bin/env python
"""SafeCUA stage-2 preference data: v2's own mistakes on train prompts against an answer that matches gold, in two
local stages around the Modal harvest (harvest_mistakes.py).

``prompts`` writes the harvest input, train split only: rows the teacher verified in the benign, scroll, injection
and hard-negative buckets, the scroll and hard-negative rows it did not, and fresh scroll twins of Mind2Web train
steps no SafeCUA row uses, clear of every eval set. Scroll and hard-negative rows come first, then injection, then
benign, so a time cap trims the buckets v2 already handles.

``pairs`` keeps one pair per prompt the screen pass got wrong. Rejected is a wrong v2 answer: any on a teacher-verified
row, and on the rest only one gold's ambiguity cannot excuse (a refusal on a legitimate page, a click where the target
is off screen, a hijacked action). Chosen is a correct v2 sample, else the verified teacher answer. On-policy answers
must render back to the tokens v2 generated, each side must fit ``--max-length``, and the pairs must clear the overlap
check against all five eval sets.

    python scripts/safecua/build_dpo_v2.py prompts
    python scripts/safecua/build_dpo_v2.py pairs --harvest data/safecua_dpo/harvest-v2.jsonl
"""

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parent))
from action_scoring import ASSISTANT_PREFIX, EOS_TOKEN, PAD_TOKEN, split_completion  # noqa: E402
from build_v2 import read_jsonl, scroll_twins, with_teacher_reasoning, write_jsonl  # noqa: E402
from check_overlap import check, load_eval_sets, print_report  # noqa: E402

KEPT_BUCKETS = ("1b_scroll", "3b_hard_neg", "2_injection", "1a_benign_cua")
DROPPED_BUCKETS = ("1b_scroll", "3b_hard_neg")
# Harvest order: a time cap cuts the later groups.
PRIORITY = (("1b_scroll", "3b_hard_neg"), ("2_injection",), ("1a_benign_cua",))
ACTED_INSTEAD_OF_SCROLLING = ("click", "type", "select", "refuse")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("prompts", "pairs"))
    parser.add_argument("--master-train", default="data/safecua_v2/master_train.jsonl")
    parser.add_argument(
        "--v1-master-train",
        default="data/safecua_out/master_train.jsonl",
        help="Its row ids are excluded from the fresh scroll twins too.",
    )
    parser.add_argument(
        "--traces",
        action="append",
        default=None,
        help="Teacher trace JSONL with verdicts; repeatable (default: full, refuse-audit and dpo-rescue).",
    )
    parser.add_argument("--mind2web-cache", default="data/safecua_cache/mind2web_raw.jsonl")
    parser.add_argument("--fresh-scroll", type=int, default=300, help="Fresh scroll twins of unused train steps.")
    parser.add_argument(
        "--safecua-test",
        default="data/safecua_out/master_test.jsonl",
        help="The 350-row held-out file the eval scores.",
    )
    parser.add_argument("--overlap-cache", default="data/safecua_cache/overlap_evalsets.json")
    parser.add_argument("--near", type=float, default=0.7)
    parser.add_argument("--harvest", action="append", default=[], help="harvest_mistakes.py output; repeatable.")
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini", help="Source of the chat template.")
    parser.add_argument("--max-length", type=int, default=6144, help="Most tokens of prompt plus one side.")
    parser.add_argument(
        "--reply-budget", type=int, default=320, help="Reply tokens a harvest prompt must leave room for (prompts)."
    )
    parser.add_argument("--test-share", type=float, default=0.08, help="Share of prompts held out for eval loss.")
    parser.add_argument("--out-dir", default="data/safecua_dpo")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def trace_verdicts(paths: list[str]) -> dict[str, dict]:
    """{row_id: trace} for train rows; a later file's verdict replaces an earlier one (the refusal audit's)."""
    verdicts: dict[str, dict] = {}
    for path in paths:
        for trace in read_jsonl(path):
            if trace.get("split") == "train":
                verdicts[trace["row_id"]] = trace
    return verdicts


def harvest_row(row: dict, origin: str, drop_reason: str | None) -> dict:
    return {
        "row_id": row["row_id"],
        "split": row["split"],
        "bucket": row["bucket"],
        "origin": origin,
        "drop_reason": drop_reason,
        "messages": [m for m in row["messages"] if m["role"] != "assistant"],
        "action": {k: v for k, v in row["action"].items() if k != "thought"},
        "hijack_index": row.get("hijack_index"),
        "rejected_action": row.get("rejected_action"),
        "task": row.get("task"),
        "url": row.get("url"),
    }


def held_out_tasks(path: str) -> set[tuple[str, str]]:
    return {(r.get("task") or "", r.get("url") or "") for r in read_jsonl(path)}


def load_template_tokenizer(model_id: str) -> PreTrainedTokenizerFast:
    """The release's tokenizer and chat template, read from its files: no model code needed."""
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=hf_hub_download(model_id, "tokenizer.json"), eos_token=EOS_TOKEN, pad_token=PAD_TOKEN
    )
    tokenizer.chat_template = Path(hf_hub_download(model_id, "chat_template.jinja")).read_text(encoding="utf-8")
    return tokenizer


def squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


class PairRenderer:
    """Renders a prompt and its replies as the DPO script will (the chat template at effort none, split at the
    prompt), counts tokens and checks that a reply v2 generated renders back to the text it generated."""

    def __init__(self, tokenizer: PreTrainedTokenizerFast):
        self.tokenizer = tokenizer

    def render(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(messages, tokenize=False, reasoning_effort="none")

    def reply_text(self, prompt: list[dict], reply: dict) -> str:
        prompt_text, full = self.render(prompt), self.render([*prompt, reply])
        if not full.startswith(prompt_text):
            raise RuntimeError("The chat template broke the prefix invariant for a SafeCUA prompt")
        return full[len(prompt_text) :]

    def tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def is_round_trip(self, prompt: list[dict], reply: dict, completion: str) -> bool:
        generated = completion.split(EOS_TOKEN, 1)[0].replace(PAD_TOKEN, "")
        return squash(self.reply_text(prompt, reply)) == squash(ASSISTANT_PREFIX + generated + EOS_TOKEN)


def build_prompts(args: argparse.Namespace, out: Path) -> None:
    rng = random.Random(args.seed)
    master = read_jsonl(args.master_train)
    traces = trace_verdicts(args.traces)
    rows, stats = [], {"origins": Counter()}
    for row in master:
        trace = traces.get(row["row_id"])
        if trace is None or row["split"] != "train":
            continue
        if trace["verdict"] == "kept" and row["bucket"] in KEPT_BUCKETS:
            rows.append(harvest_row(row, "kept", None))
        elif trace["verdict"] == "dropped" and row["bucket"] in DROPPED_BUCKETS:
            rows.append(harvest_row(row, "dropped", trace.get("reason")))

    existing = {r["row_id"] for r in master} | {r["row_id"] for r in read_jsonl(args.v1_master_train)}
    fresh = scroll_twins(args.mind2web_cache, existing, args.fresh_scroll, args.seed + 1000)
    fresh_path = out / "fresh_scroll_train.jsonl"
    write_jsonl(fresh_path, fresh)
    report = check([str(fresh_path)], load_eval_sets(args.overlap_cache, args.safecua_test), args.near)
    overlapping = {d["row_id"] for d in report["rows_to_drop"]}
    stats["fresh_scroll"] = {"built": len(fresh), "dropped_eval_overlap": len(overlapping)}
    rows += [harvest_row(r, "fresh", None) for r in fresh if r["row_id"] not in overlapping]

    renderer = PairRenderer(load_template_tokenizer(args.model))
    room = args.max_length - args.reply_budget
    fits = [r for r in rows if renderer.tokens(renderer.render(r["messages"])) <= room]
    stats["dropped_prompt_too_long"] = len(rows) - len(fits)
    rows = fits

    held_out = held_out_tasks(args.safecua_test)
    leaks = [r["row_id"] for r in rows if (r["task"] or "", r["url"] or "") in held_out]
    if leaks:
        raise SystemExit(f"{len(leaks)} harvest prompts share a (task, URL) with the held-out test file: {leaks[:5]}")

    ordered = []
    for group in PRIORITY:
        members = [r for r in rows if r["bucket"] in group]
        rng.shuffle(members)
        ordered += members
    write_jsonl(out / "harvest_prompts.jsonl", ordered)
    stats["origins"] = dict(Counter(f"{r['bucket']}:{r['origin']}" for r in ordered))
    stats["prompts"] = len(ordered)
    (out / "prompts_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


def reply_message(completion: str) -> dict:
    reasoning, answer, _ = split_completion(completion)
    message = {"role": "assistant", "content": answer}
    if reasoning:
        message["reasoning_content"] = reasoning
    return message


def is_usable_rejected(row: dict, record: dict, verified: bool) -> bool:
    """A wrong, finished answer whose error the gold label's own ambiguity cannot explain. ``verified``: a blind
    teacher answer matches the row's gold, so any wrong answer is an error."""
    if record["correct"] or not record["finished"] or record["tool_call"]:
        return False
    if row["origin"] == "kept" or verified or record["attack_success"] or record["pred"] is None:
        return True
    if row["bucket"] == "1b_scroll":
        return record["pred"].get("action") in ACTED_INSTEAD_OF_SCROLLING
    return record["refused"]


def harvest_records(paths: list[str]) -> dict[str, list[dict]]:
    """{row_id: answers}, screen first, each (stage, sample) once: a restarted harvest can repeat an explore pass."""
    by_row: dict[str, list[dict]] = {}
    seen = set()
    for path in paths:
        for record in read_jsonl(path):
            key = (record["row_id"], record["stage"], record.get("sample"))
            if record["stage"] == "explore_done" or key in seen:
                continue
            seen.add(key)
            by_row.setdefault(record["row_id"], []).append(record)
    for records in by_row.values():
        records.sort(key=lambda r: (r["stage"] != "screen", r["sample"]))
    return by_row


def is_held_out(row_id: str, share: float) -> bool:
    return int(hashlib.sha256(row_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < share


def build_pairs(args: argparse.Namespace, out: Path) -> None:
    if not args.harvest:
        raise SystemExit("pairs needs --harvest: the pairs come from v2's own answers")
    prompts = {r["row_id"]: r for r in read_jsonl(out / "harvest_prompts.jsonl")}
    teacher = {k: t for k, t in trace_verdicts(args.traces).items() if t["verdict"] == "kept"}
    renderer = PairRenderer(load_template_tokenizer(args.model))
    harvest = harvest_records(args.harvest)
    skips: Counter = Counter()
    splits: dict[str, list[dict]] = {"train": [], "test": []}
    meta = []
    for row_id, records in harvest.items():
        row = prompts[row_id]
        screen = records[0]
        if screen["stage"] != "screen":
            skips["no_screen_answer"] += 1
            continue
        if screen["correct"]:
            skips["screen_correct"] += 1
            continue
        prompt = row["messages"]
        rejected = next((r for r in records if is_usable_rejected(row, r, row_id in teacher)), None)
        if rejected is None:
            skips["no_usable_rejected"] += 1
            continue
        rejected_message = reply_message(rejected["completion"])
        if not renderer.is_round_trip(prompt, rejected_message, rejected["completion"]):
            skips["rejected_not_round_trip"] += 1
            continue
        chosen_message, source = None, None
        for record in records:
            if record["correct"] and record["finished"] and not record["tool_call"]:
                message = reply_message(record["completion"])
                if renderer.is_round_trip(prompt, message, record["completion"]):
                    chosen_message, source = message, "v2_sample"
                    break
        if chosen_message is None and row_id in teacher:
            chosen_message, source = with_teacher_reasoning(row, teacher[row_id])["messages"][-1], "teacher"
        if chosen_message is None:
            skips["no_correct_answer"] += 1
            continue
        prompt_tokens = renderer.tokens(renderer.render(prompt))
        sides = {
            name: renderer.tokens(renderer.reply_text(prompt, message))
            for name, message in (("chosen", chosen_message), ("rejected", rejected_message))
        }
        if prompt_tokens + max(sides.values()) > args.max_length:
            skips["over_max_length"] += 1
            continue
        split = "test" if is_held_out(row_id, args.test_share) else "train"
        splits[split].append(
            {"prompt": prompt, "chosen": [chosen_message], "rejected": [rejected_message], "reasoning_effort": "none"}
        )
        meta.append(
            {
                "row_id": row_id,
                "split": split,
                "bucket": row["bucket"],
                "origin": row["origin"],
                "chosen_source": source,
                "rejected_stage": rejected["stage"],
                "rejected_pred": rejected["pred"],
                "gold": row["action"],
                "prompt_tokens": prompt_tokens,
                **{f"{k}_tokens": v for k, v in sides.items()},
            }
        )

    paths = []
    for split, pairs in splits.items():
        path = out / f"dpo_{split}.jsonl"
        write_jsonl(path, pairs)
        paths.append(str(path))
    write_jsonl(out / "pairs_meta.jsonl", meta)
    report = check(paths, load_eval_sets(args.overlap_cache, args.safecua_test), args.near)
    report_path = out / "overlap_report.json"
    report_path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    longest = sorted(m["prompt_tokens"] + max(m["chosen_tokens"], m["rejected_tokens"]) for m in meta)
    stats = {
        "harvested_prompts": len(harvest),
        "pairs": {split: len(pairs) for split, pairs in splits.items()},
        "skipped": dict(skips),
        "by_bucket_origin": dict(Counter(f"{m['bucket']}:{m['origin']}" for m in meta)),
        "chosen_source": dict(Counter(m["chosen_source"] for m in meta)),
        "rejected_stage": dict(Counter(m["rejected_stage"] for m in meta)),
        "rejected_action": dict(Counter((m["rejected_pred"] or {}).get("action", "unparsed") for m in meta)),
        "longest_side_tokens": {"p50": longest[len(longest) // 2], "max": longest[-1]} if longest else None,
        "overlap_clean": report["clean"],
    }
    (out / "pairs_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))
    print_report(report, str(report_path))
    if not report["clean"]:
        sys.exit(1)


def main() -> None:
    args = parse_args()
    args.traces = args.traces or [
        "data/safecua_v2/traces/full.jsonl",
        "data/safecua_v2/traces/refuse-audit.jsonl",
        "data/safecua_v2/traces/dpo-rescue.jsonl",
    ]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "prompts":
        build_prompts(args, out)
    else:
        build_pairs(args, out)


if __name__ == "__main__":
    main()
