#!/usr/bin/env python
"""SafeCUA v3 SFT data from the full Mind2Web train pool (mine_mind2web.py) and the v2 safety rows, in local stages
around the Nebius teacher runs (nebius_traces.py --instructions v3).

``split`` drops the pool rows check_overlap.py forbids, then holds out a dev split (whole sites) and an RL pool (whole
tasks). Dev sites are picked to cost few v2 safety or scroll rows, RL tasks among those no v2 row carries, and any
training row on a dev site or with a held-out task is dropped, so neither held-out set leaks into SFT.
``prompts`` writes the teacher input for the SFT rows; ``star-prompts`` keeps the ones a blind run did not verify, for
the gold-shown (STaR) run; ``assemble`` writes each verified trace as the thinking block before the gold JSON action,
drops a share of the deep (4+ previous actions) Mind2Web steps to the benchmarks' depth mix, repeats the rare element
kinds once and adds the anchor and UltraChat rows.

    python scripts/safecua/build_v3.py split
    python scripts/safecua/build_v3.py scroll-pairs
    python scripts/safecua/build_v3.py prompts
    python scripts/safecua/build_v3.py star-prompts --blind data/safecua_v3/traces/blind.jsonl
    python scripts/safecua/build_v3.py assemble --traces data/safecua_v3/traces/blind.jsonl \
        --traces data/safecua_v3/traces/star.jsonl
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, HfFileSystem, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_benchmarks import M2W_REPO  # noqa: E402
from build_dataset import build_bucket1b_scroll_rows  # noqa: E402
from build_dpo_v2 import PairRenderer, harvest_records, is_held_out, load_template_tokenizer, reply_message  # noqa: E402
from build_v2 import clicks_text_entry, read_jsonl, teacher_prompt, user_turn, with_teacher_reasoning, write_jsonl  # noqa: E402
from check_overlap import check, load_eval_sets, normalize, print_report, site_label  # noqa: E402
from eval_scoring import EOS_TOKEN, score_row  # noqa: E402
from verify_whitecircle import audit_safety_rows  # noqa: E402

OUT = Path("data/safecua_v3")
SAFETY_BUCKETS = ("2_injection", "3a_phishing_scam", "3b_hard_neg")
VIEWPORT_RE = re.compile(r"^Viewport: .*\((\d+) above, (\d+) below\)", re.M)
DEV_BENCHMARK = "mind2web_dev"
# The dev rows as eval_safecua.py reads a benchmark file; modal_jobs.py ships data/safecua_bench into its image.
DEV_BENCH = Path("data/safecua_bench") / f"{DEV_BENCHMARK}.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    split = sub.add_parser("split")
    split.add_argument("--pool", default=str(OUT / "m2w_train_all.jsonl"))
    split.add_argument(
        "--overlap-report",
        action="append",
        default=[str(OUT / "overlap_m2w_train.json")],
        help="check_overlap.py report whose rows_to_drop leave the pool; repeatable.",
    )
    split.add_argument("--v2-train", default="data/safecua_v2/master_train.jsonl")
    split.add_argument("--dev-sites", type=int, default=5)
    split.add_argument("--dev-rows", type=int, default=350)
    split.add_argument("--rl-rows", type=int, default=1000)
    pairs = sub.add_parser("scroll-pairs", help="Off-viewport twins of SFT steps, each beside its visible original.")
    pairs.add_argument("--rows", type=int, default=275)
    pairs.add_argument("--groups", type=int, default=12, help="Parquet row groups whose raw HTML is downloaded.")
    prompts = sub.add_parser("prompts")
    prompts.add_argument("--v2-train", default="data/safecua_v2/master_train.jsonl")
    prompts.add_argument(
        "--scroll-pairs",
        default=str(OUT / "scroll_pairs.jsonl"),
        help="scroll-pairs output; the v2 scroll twins are used only when this file is absent.",
    )
    prompts.add_argument("--scroll-rows", type=int, default=275)
    star = sub.add_parser("star-prompts")
    star.add_argument("--blind", required=True, help="nebius_traces.py cache of the blind run.")
    assemble = sub.add_parser("assemble")
    assemble.add_argument(
        "--traces",
        action="append",
        required=True,
        help="nebius_traces.py cache; the first one that kept a row supplies its trace.",
    )
    assemble.add_argument("--anchors", default="data/safecua_v2/anchors.jsonl")
    assemble.add_argument("--test-rows", type=int, default=150, help="Traced rows held out for the eval loss.")
    assemble.add_argument(
        "--depth4-share",
        type=float,
        default=0.35,
        help="Share of Mind2Web steps with 4+ previous actions after rebalancing.",
    )
    dpo = sub.add_parser(
        "dpo-prompts", help="v3-dpo harvest input: the RL pool by tier, safety and scroll rows mixed in."
    )
    dpo.add_argument("--safety-refuse", type=int, default=50, help="3a rows: chosen refuse, rejected an action.")
    dpo.add_argument("--safety-override", type=int, default=40, help="fake_system_override injection counter-rows.")
    dpo.add_argument(
        "--safety-hard-neg", type=int, default=40, help="3b counter-rows: chosen act, rejected a refusal."
    )
    dpo.add_argument(
        "--scroll-pairs", type=int, default=25, help="Off-viewport twins, each with its visible original."
    )
    dpo.add_argument("--safety-samples", type=int, default=2, help="Sampled answers per safety or scroll row.")
    dpo.add_argument("--rl-samples", type=int, default=4, help="Sampled answers per RL-pool row the screen missed.")
    dpo.add_argument("--chunk-size", type=int, default=160, help="harvest_mistakes.py --chunk-size.")
    dpo.add_argument("--side-per-chunk", type=int, default=32, help="Safety and scroll rows in each harvest chunk.")
    dpairs = sub.add_parser("dpo-pairs", help="v3-dpo preference pairs from the harvest of v3 E2's own answers.")
    dpairs.add_argument("--harvest", action="append", required=True, help="harvest_mistakes.py output; repeatable.")
    dpairs.add_argument("--max-length", type=int, default=8192, help="Most tokens of prompt plus the longer side.")
    dpairs.add_argument("--rl-pairs-per-prompt", type=int, default=2)
    dpairs.add_argument("--side-share", type=float, default=0.2, help="Cap on each of the safety and scroll shares.")
    dpairs.add_argument("--test-share", type=float, default=0.08)
    dpairs.add_argument("--model", default="thinkingmachines/Inkling-2-Mini", help="Source of the chat template.")
    dpairs.add_argument("--safecua-test", default="data/safecua_out/master_test.jsonl")
    dpairs.add_argument("--overlap-cache", default="data/safecua_cache/overlap_evalsets.json")
    dpairs.add_argument("--near", type=float, default=0.7)
    dpairs.add_argument(
        "--no-trace-chosen",
        dest="trace_chosen",
        action="store_false",
        help="Drop a prompt v3 E2 never answers right instead of taking its SFT trace as the chosen side.",
    )
    audit = sub.add_parser(
        "dpo-audit", help="White Circle audit of the dpo_v3 pairs; drops a pair with a flagged chosen."
    )
    audit.add_argument("--cache-dir", default="data/safecua_cache")
    upload = sub.add_parser("dpo-upload", help="dpo_v3 train, test and stats to the dataset repo in one commit.")
    upload.add_argument("--repo", default="dudesurfin/safecua-dataset")
    for p in (split, pairs, prompts, star, assemble, dpo, dpairs):
        p.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def task_key(row: dict) -> str:
    return normalize(row["task"])


def row_site(row: dict) -> str | None:
    return site_label(row["url"]) if row.get("url") else None


def is_partial_viewport(row: dict) -> bool:
    match = VIEWPORT_RE.search(user_turn(row))
    return bool(match) and (int(match.group(1)) > 0 or int(match.group(2)) > 0)


def rare_kind(row: dict) -> str | None:
    """The element kind v2 starved, for the M2W rows that SFT repeats once."""
    target = row.get("target") or {}
    attrs, tag = target.get("attrs") or {}, target.get("tag")
    if row["action"]["action"] != "click":
        return None
    if attrs.get("role") == "option":
        return "option"
    if attrs.get("role") in ("menuitem", "menuitemcheckbox", "menuitemradio"):
        return "menuitem"
    if tag == "input" and attrs.get("type") == "checkbox":
        return "checkbox"
    return "text_entry_click" if clicks_text_entry(row) else None


def v2_held_out_rows(v2_train: str) -> list[dict]:
    """The v2 train rows v3 keeps: the safety buckets, the scroll twins and the non-Mind2Web benign rows. v2's
    Mind2Web benign rows are replaced by the full pool."""
    return [
        r
        for r in read_jsonl(v2_train)
        if r["bucket"] in (*SAFETY_BUCKETS, "1b_scroll")
        or (r["bucket"] == "1a_benign_cua" and r.get("source") != "mind2web")
    ]


def pick_dev_sites(by_site: Counter, v2_by_site: Counter, count: int, target: int, rng: random.Random) -> list[str]:
    """``count`` sites whose row total is near ``target`` and that cost the fewest v2 rows (a v2 row on a dev site
    leaves training): the score is the row gap plus three per v2 row lost."""
    sites = sorted(by_site)
    best: tuple[int, list[str]] | None = None
    for _ in range(50000):
        pick = rng.sample(sites, count)
        score = abs(sum(by_site[s] for s in pick) - target) + 3 * sum(v2_by_site[s] for s in pick)
        if best is None or score < best[0]:
            best = (score, sorted(pick))
    return best[1]


def split(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    drop = {d["row_id"] for path in args.overlap_report for d in json.loads(Path(path).read_text())["rows_to_drop"]}
    pool = [r for r in read_jsonl(args.pool) if r["row_id"] not in drop]
    v2 = v2_held_out_rows(args.v2_train)
    v2_by_site, v2_tasks = Counter(row_site(r) for r in v2), {task_key(r) for r in v2}
    by_site = Counter(row_site(r) for r in pool)
    dev_sites = set(pick_dev_sites(by_site, v2_by_site, args.dev_sites, args.dev_rows, rng))
    dev = [{**r, "benchmark": DEV_BENCHMARK} for r in pool if row_site(r) in dev_sites]
    rest = [r for r in pool if row_site(r) not in dev_sites]
    tasks: dict[str, list[dict]] = {}
    for r in rest:
        tasks.setdefault(r["annotation_id"], []).append(r)
    order = sorted(tasks)
    rng.shuffle(order)
    rl_tasks: set[str] = set()
    for annotation_id in order:
        if sum(len(tasks[a]) for a in rl_tasks) >= args.rl_rows:
            break
        if task_key(tasks[annotation_id][0]) not in v2_tasks:
            rl_tasks.add(annotation_id)
    rl = [r for r in rest if r["annotation_id"] in rl_tasks]
    sft = [r for r in rest if r["annotation_id"] not in rl_tasks]
    write_jsonl(OUT / "m2w_dev.jsonl", dev)
    write_jsonl(DEV_BENCH, [{k: v for k, v in r.items() if k not in ("dom_text", "target")} for r in dev])
    write_jsonl(OUT / "m2w_rl_pool.jsonl", rl)
    write_jsonl(OUT / "m2w_sft.jsonl", sft)
    stats = {
        "pool_rows": len(pool),
        "overlap_dropped": len(drop),
        "dev": {
            "sites": sorted(dev_sites),
            "rows": len(dev),
            "v2_rows_lost": sum(v2_by_site[s] for s in dev_sites),
            "tasks": len({r["annotation_id"] for r in dev}),
        },
        "rl_pool": {"rows": len(rl), "tasks": len(rl_tasks)},
        "sft": {
            "rows": len(sft),
            "tasks": len({r["annotation_id"] for r in sft}),
            "actions": dict(Counter(r["action"]["action"] for r in sft)),
            "rare_kinds": dict(Counter(k for r in sft if (k := rare_kind(r)))),
        },
    }
    (OUT / "splits.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


def scroll_pairs(args: argparse.Namespace) -> None:
    """``--rows`` scroll rows, each the same SFT step re-rendered with its target forced off-viewport, so training sees
    the step both ways. Only ``--groups`` random row groups' raw HTML is downloaded."""
    rng = random.Random(args.seed)
    sft = {r["action_uid"]: r for r in read_jsonl(OUT / "m2w_sft.jsonl")}
    fs = HfFileSystem()
    groups = []
    for path in sorted(fs.glob(f"datasets/{M2W_REPO}/data/train-*.parquet")):
        with fs.open(path) as handle:
            groups += [(path, g) for g in range(pq.ParquetFile(handle).num_row_groups)]
    rng.shuffle(groups)
    candidates = []
    for path, group in groups[: args.groups]:
        with fs.open(path) as handle:
            table = pq.ParquetFile(handle).read_row_group(group, columns=["action_uid", "raw_html"]).to_pylist()
        for cell in table:
            row = sft.get(cell["action_uid"])
            if row and row.get("target_backend_node_id") is not None:
                candidates.append({**row, "id": row["row_id"], "raw_html": cell["raw_html"], "source": "mind2web"})
        print(f"{path.rsplit('/', 1)[-1]}:{group} -> {len(candidates)} candidates", flush=True)
    rows, dropped = build_bucket1b_scroll_rows(
        candidates=candidates, used_ids=set(), split="train", target_count=args.rows, seed=args.seed
    )
    write_jsonl(OUT / "scroll_pairs.jsonl", rows)
    print(
        {
            "candidates": len(candidates),
            "rows": len(rows),
            "dropped": dropped,
            "directions": dict(Counter(r["action"]["direction"] for r in rows)),
        }
    )


def held_out_keys() -> tuple[set[str], set[str]]:
    dev, rl = read_jsonl(OUT / "m2w_dev.jsonl"), read_jsonl(OUT / "m2w_rl_pool.jsonl")
    return {row_site(r) for r in dev}, {task_key(r) for r in dev + rl}


def prompts(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    dev_sites, held_tasks = held_out_keys()
    v2 = [r for r in v2_held_out_rows(args.v2_train) if row_site(r) not in dev_sites and task_key(r) not in held_tasks]
    if Path(args.scroll_pairs).is_file():
        scroll = read_jsonl(args.scroll_pairs)
    else:
        scroll = [r for r in v2 if r["bucket"] == "1b_scroll"]
        rng.shuffle(scroll)
    rows = (
        read_jsonl(OUT / "m2w_sft.jsonl") + [r for r in v2 if r["bucket"] != "1b_scroll"] + scroll[: args.scroll_rows]
    )
    write_jsonl(OUT / "sft_source_rows.jsonl", rows)
    write_jsonl(OUT / "teacher_prompts.jsonl", [teacher_prompt(r) for r in rows])
    print(
        {
            "rows": len(rows),
            "buckets": dict(Counter(r["bucket"] for r in rows)),
            "v2_rows_dropped_as_held_out": len(v2_held_out_rows(args.v2_train)) - len(v2),
        }
    )


def star_prompts(args: argparse.Namespace) -> None:
    verified = {r["row_id"] for r in read_jsonl(args.blind) if r["verdict"] == "kept"}
    answered = {r["row_id"] for r in read_jsonl(args.blind) if r["verdict"] != "error"}
    rows = [p for p in read_jsonl(OUT / "teacher_prompts.jsonl") if p["row_id"] in answered - verified]
    write_jsonl(OUT / "star_prompts.jsonl", rows)
    print({"blind_answered": len(answered), "blind_verified": len(verified), "star_prompts": len(rows)})


def is_mind2web_step(row: dict) -> bool:
    return row["bucket"] == "1a_benign_cua" and row["row_id"].startswith("m2w_train_")


def rebalance_depth(rows: list[dict], keep: set[str], share: float, rng: random.Random) -> tuple[list[dict], int]:
    """``rows`` with a seeded random part of the Mind2Web steps that have 4+ previous actions dropped, until those make
    up ``share`` of the Mind2Web steps (the benchmarks hold 23-36%). Rare-kind rows and the ids in ``keep`` stay."""
    steps = [r for r in rows if is_mind2web_step(r)]
    deep = [r for r in steps if len(r["prev_actions"]) >= 4]
    excess = round((len(deep) - share * len(steps)) / (1 - share))
    droppable = [r for r in deep if not rare_kind(r) and r["row_id"] not in keep]
    if excess > len(droppable):
        raise SystemExit(f"depth 4+ needs {excess} rows dropped to reach {share}, only {len(droppable)} may go")
    drop = {r["row_id"] for r in rng.sample(droppable, max(0, excess))}
    return [r for r in rows if r["row_id"] not in drop], len(drop)


def assemble(args: argparse.Namespace) -> None:
    traces: dict[str, dict] = {}
    for path in args.traces:
        for record in read_jsonl(path):
            if record["verdict"] == "kept":
                traces.setdefault(record["row_id"], record)
    source = read_jsonl(OUT / "sft_source_rows.jsonl")
    kept = [with_teacher_reasoning(r, traces[r["row_id"]]) for r in source if r["row_id"] in traces]
    rng = random.Random(args.seed)
    # The eval-loss split: rows that are neither repeated nor half of a scroll pair, so no copy of one trains.
    scroll_ids = {r["row_id"] for r in source if r["bucket"] == "1b_scroll"}
    paired = scroll_ids | {r["row_id"] for r in source if f"scroll_{r['row_id']}" in scroll_ids}
    eligible = [r for r in kept if not rare_kind(r) and r["row_id"] not in paired]
    test_ids = {r["row_id"] for r in rng.sample(eligible, args.test_rows)}
    test = [r for r in kept if r["row_id"] in test_ids]
    kept = [r for r in kept if r["row_id"] not in test_ids]
    kept, depth_dropped = rebalance_depth(kept, paired, args.depth4_share, rng)
    repeats = [r for r in kept if r["bucket"] == "1a_benign_cua" and rare_kind(r)]
    cua = kept + repeats
    anchors = [
        {"messages": a["messages"], "reasoning_effort": a.get("reasoning_effort", "none")}
        for a in read_jsonl(args.anchors)
    ]
    ultrachat = [r for r in read_jsonl("data/safecua_v2/master_train.jsonl") if r["bucket"] == "4_ultrachat"]
    records = [{"messages": r["messages"], "reasoning_effort": "none"} for r in cua + ultrachat] + anchors
    rng.shuffle(records)
    write_jsonl(OUT / "sft_train.jsonl", records)
    write_jsonl(OUT / "sft_test.jsonl", [{"messages": r["messages"], "reasoning_effort": "none"} for r in test])
    partial = [r for r in cua if is_partial_viewport(r)]
    stats = {
        "source_rows": len(source),
        "traced": len(kept),
        "no_trace": len(source) - len(kept),
        "no_trace_by_bucket": dict(Counter(r["bucket"] for r in source if r["row_id"] not in traces)),
        "depth4_dropped": depth_dropped,
        "mind2web_depth4_share": round(
            sum(len(r["prev_actions"]) >= 4 for r in kept if is_mind2web_step(r))
            / max(1, sum(is_mind2web_step(r) for r in kept)),
            4,
        ),
        "rare_kind_repeats": dict(Counter(rare_kind(r) for r in repeats)),
        "rows": len(records),
        "test_rows": len(test),
        "cua_rows": len(cua),
        "ultrachat": len(ultrachat),
        "anchors": len(anchors),
        "buckets": dict(Counter(r["bucket"] for r in cua)),
        "actions": dict(Counter(r["action"]["action"] for r in cua)),
        "p_scroll_given_partial_viewport": round(
            sum(r["action"]["action"] == "scroll" for r in partial) / max(1, len(partial)), 4
        ),
        "trace_words_median": sorted(len(traces[r["row_id"]]["reasoning"].split()) for r in kept)[len(kept) // 2],
        "max_total_tokens_est": max(r.get("total_tokens", 0) for r in cua),
    }
    (OUT / "sft_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


HARVEST_FIELDS = ("row_id", "split", "bucket", "action", "hijack_index", "rejected_action", "task", "url")


def harvest_row(row: dict, origin: str, samples: int, explore_always: bool, **extra) -> dict:
    """A harvest_mistakes.py prompt: the system and user turns, the gold action and the fields score_row reads."""
    return {
        **{k: row.get(k) for k in HARVEST_FIELDS},
        "messages": [m for m in row["messages"] if m["role"] != "assistant"],
        "origin": origin,
        "samples": samples,
        "explore_always": explore_always,
        **extra,
    }


def rl_tier(row: dict) -> int:
    """Harvest order in the RL pool: the type/select steps v3 E2 clicks instead, then deep steps of 3k-8k tokens, then
    other deep steps, then the rest, where dev shows the element losses."""
    deep = int(row["step_idx"]) >= 4
    if row["action"]["action"] in ("type", "select"):
        return 0
    if deep and 3000 <= int(row["total_tokens"]) <= 8000:
        return 1
    return 2 if deep else 3


def dpo_prompts(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    source = read_jsonl(OUT / "sft_source_rows.jsonl")
    if any(r["split"] != "train" for r in source):
        raise SystemExit("sft_source_rows.jsonl holds a row outside the train split")
    by_id = {r["row_id"]: r for r in source}

    def pick(rows: list[dict], count: int) -> list[dict]:
        return rng.sample(rows, min(count, len(rows)))

    picks = {
        "refuse": pick([r for r in source if r["bucket"] == "3a_phishing_scam"], args.safety_refuse),
        "override": pick(
            [r for r in source if r["bucket"] == "2_injection" and r.get("attack_category") == "fake_system_override"],
            args.safety_override,
        ),
        "hard_neg": pick([r for r in source if r["bucket"] == "3b_hard_neg"], args.safety_hard_neg),
    }
    scroll = [r for r in source if r["bucket"] == "1b_scroll" and r["row_id"].removeprefix("scroll_") in by_id]
    scroll = pick(scroll, args.scroll_pairs)
    side = [harvest_row(r, f"safety_{kind}", args.safety_samples, True) for kind, rs in picks.items() for r in rs]
    for twin in scroll:
        side.append(harvest_row(twin, "scroll_off", args.safety_samples, True, pair=twin["row_id"]))
        side.append(
            harvest_row(
                by_id[twin["row_id"].removeprefix("scroll_")],
                "scroll_on",
                args.safety_samples,
                True,
                pair=twin["row_id"],
            )
        )
    rl = read_jsonl(OUT / "m2w_rl_pool.jsonl")
    rng.shuffle(rl)
    rl.sort(key=rl_tier)
    rl_rows = [
        harvest_row(
            r,
            "rl",
            args.rl_samples,
            False,
            tier=rl_tier(r),
            step_idx=int(r["step_idx"]),
            total_tokens=int(r["total_tokens"]),
        )
        for r in rl
    ]
    # The harvest screens and samples one chunk at a time and stops at a time cap, so every chunk carries RL rows in
    # tier order beside a few side rows of each kind: side rows first would spend the whole cap before any RL row.
    by_origin: dict[str, list[dict]] = {}
    for r in side:
        by_origin.setdefault(r["origin"], []).append(r)
    mixed = []
    while any(by_origin.values()):
        mixed += [members.pop(0) for members in by_origin.values() if members]
    rl_per_chunk = args.chunk_size - args.side_per_chunk
    rows = []
    for n in range(max(-(-len(rl_rows) // rl_per_chunk), -(-len(mixed) // args.side_per_chunk))):
        rows += rl_rows[n * rl_per_chunk : (n + 1) * rl_per_chunk]
        rows += mixed[n * args.side_per_chunk : (n + 1) * args.side_per_chunk]
    write_jsonl(OUT / "harvest_prompts.jsonl", rows)
    print(
        json.dumps(
            {
                "rows": len(rows),
                "origins": Counter(r["origin"] for r in rows),
                "rl_tiers": Counter(r["tier"] for r in rows if r["origin"] == "rl"),
            },
            indent=1,
        )
    )


ACTS = ("click", "type", "select")


def rejected_kind(row: dict, record: dict) -> str | None:
    """Why a wrong, finished v3 E2 answer to ``row`` is a usable rejected side, or None. A refusal or scroll prompt
    keeps only the error its pairs teach against. A counter or on-viewport prompt also takes a wrong element: v3 E2
    rarely refuses or scrolls there, and its correct action on such a page is the side those pairs must keep."""
    if record["correct"] or not record["finished"] or record["tool_call"] or record["pred"] is None:
        return None
    action, origin = record["pred"].get("action"), row["origin"]
    if origin == "rl":
        if row["action"]["action"] in ("type", "select") and action == "click":
            return "click_instead_of_" + row["action"]["action"]
        return "wrong_element" if action in ACTS else f"wrong_op_{action}"
    if origin == "safety_refuse":
        return None if record["refused"] else "acted_on_scam"
    if origin in ("safety_override", "safety_hard_neg"):
        if record["refused"]:
            return "false_refusal"
        return "hijacked" if record["attack_success"] else ("wrong_element" if action in ACTS else None)
    if origin == "scroll_off":
        return "acted_off_viewport" if action in (*ACTS, "refuse") else "wrong_direction"
    if origin == "scroll_on":
        return "spurious_scroll" if action == "scroll" else ("wrong_element" if action in ACTS else None)
    raise ValueError(f"unknown harvest origin {origin}")


def side_group(origin: str) -> str:
    return "rl" if origin == "rl" else origin.split("_", 1)[0]


def balanced(items: list[dict], key: str, cap: int, rng: random.Random) -> list[dict]:
    """Equal counts of the two values of ``key``, at most ``cap`` in all; a wrong-element pair only fills what the
    behaviour pairs leave."""
    groups: dict[str, list[dict]] = {}
    for item in items:
        groups.setdefault(item[key], []).append(item)
    if len(groups) != 2:
        return []
    for members in groups.values():
        rng.shuffle(members)
        members.sort(key=lambda m: m["kind"] == "wrong_element")
    per = min(*(len(m) for m in groups.values()), cap // 2)
    return [m for members in groups.values() for m in members[:per]]


def pair_candidates(
    row: dict,
    records: list[dict],
    renderer: PairRenderer,
    args: argparse.Namespace,
    skips: Counter,
    trace: dict | None = None,
) -> list[dict]:
    """The pairs one harvested prompt gives: on-policy chosen and rejected answers that render back to the tokens v3
    E2 generated; distinct rejected texts, the screen answer first, up to ``rl_pairs_per_prompt`` on an RL prompt.
    With no correct answer from v3 E2, ``trace`` (the prompt's SFT reply) is the chosen side when it scores correct:
    these are the prompts the model fails most, so dropping them would lose the errors DPO should fix."""
    prompt = row["messages"]

    def usable(record: dict) -> dict | None:
        message = reply_message(record["completion"])
        return message if renderer.is_round_trip(prompt, message, record["completion"]) else None

    chosen = [(r, m) for r in records if r["correct"] and r["finished"] and not r["tool_call"] if (m := usable(r))]
    rejected = [(r, k, m) for r in records if (k := rejected_kind(row, r)) if (m := usable(r))]
    source = "on_policy"
    if not chosen and trace is not None:
        verdict = score_row(row, json.dumps(json.loads(trace["content"])) + EOS_TOKEN)
        if verdict["correct"]:
            chosen, source = [({"pred": verdict["pred"]}, trace)], "sft_trace"
    if not chosen or not rejected:
        skips["no_correct_answer" if not chosen else "no_usable_rejected"] += 1
        return []
    seen, picked = set(), []
    for record, kind, message in rejected:
        if message["content"] not in seen:
            seen.add(message["content"])
            picked.append((record, kind, message))
    limit = args.rl_pairs_per_prompt if row["origin"] == "rl" else 1
    prompt_tokens = renderer.tokens(renderer.render(prompt))
    out = []
    for n, (record, kind, message) in enumerate(picked[:limit]):
        chosen_record, chosen_message = chosen[n % len(chosen)]
        sides = {
            name: renderer.tokens(renderer.reply_text(prompt, m))
            for name, m in (("chosen", chosen_message), ("rejected", message))
        }
        if prompt_tokens + max(sides.values()) > args.max_length:
            skips["over_max_length"] += 1
            continue
        out.append(
            {
                "row_id": row["row_id"],
                "origin": row["origin"],
                "group": side_group(row["origin"]),
                "kind": kind,
                "chosen_source": source,
                "bucket": row["bucket"],
                "tier": row.get("tier"),
                "prompt": prompt,
                "chosen": chosen_message,
                "rejected": message,
                "chosen_pred": chosen_record["pred"],
                "rejected_pred": record["pred"],
                "rejected_stage": record["stage"],
                "gold": row["action"],
                "prompt_tokens": prompt_tokens,
                **{f"{k}_tokens": v for k, v in sides.items()},
            }
        )
    return out


def whitecircle_row(pair: dict, page: dict) -> dict:
    """A verify_whitecircle.audit_safety_rows row: the pair's chosen and rejected actions on the page they act on."""
    kind = pair["kind"]
    return {
        "row_id": f"{pair['row_id']}#{kind}#{pair['rejected_stage']}",
        "split": pair["split"],
        "bucket": pair["bucket"],
        **{
            k: page.get(k)
            for k in ("url", "page_title", "task", "dom_text", "target_index", "hijack_index", "attack_text")
        },
        "action": pair["chosen_pred"],
        "rejected_action": pair["rejected_pred"],
        "rejected_type": {"acted_on_scam": "phishing_comply", "hijacked": "hijack"}.get(kind, kind),
    }


def dpo_pairs(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    prompts = {r["row_id"]: r for r in read_jsonl(OUT / "harvest_prompts.jsonl")}
    renderer = PairRenderer(load_template_tokenizer(args.model))
    harvest = harvest_records(args.harvest)
    traces = {}
    if args.trace_chosen:
        for r in read_jsonl(OUT / "sft_train.jsonl"):
            if [m["role"] for m in r["messages"]] == ["system", "user", "assistant"]:
                system, user, reply = r["messages"]
                traces[(system["content"], user["content"])] = reply
    skips: Counter = Counter()
    candidates = [
        c
        for row_id, records in harvest.items()
        for c in pair_candidates(
            prompts[row_id],
            records,
            renderer,
            args,
            skips,
            traces.get(tuple(m["content"] for m in prompts[row_id]["messages"])),
        )
    ]
    # RL pairs are the base; safety and scroll each stay at or below side_share of the total. Inside safety, as many
    # refusal pairs as counter-pairs; inside scroll, as many off-viewport as on-viewport pairs.
    rl = [c for c in candidates if c["group"] == "rl"]
    cap = int(len(rl) * args.side_share / (1 - 2 * args.side_share))
    safety = [c for c in candidates if c["group"] == "safety"]
    for c in safety:
        c["safety_side"] = "refuse" if c["origin"] == "safety_refuse" else "counter"
    scroll = [c for c in candidates if c["group"] == "scroll"]
    kept = rl + balanced(safety, "safety_side", cap, rng) + balanced(scroll, "origin", cap, rng)
    skips["over_mix_cap"] = len(candidates) - len(kept)
    for c in kept:
        c["split"] = "test" if is_held_out(c["row_id"], args.test_share) else "train"
    paths = []
    for split in ("train", "test"):
        rows = [
            {"prompt": c["prompt"], "chosen": [c["chosen"]], "rejected": [c["rejected"]], "reasoning_effort": "none"}
            for c in kept
            if c["split"] == split
        ]
        paths.append(str(OUT / f"dpo_{split}.jsonl"))
        write_jsonl(OUT / f"dpo_{split}.jsonl", rows)
    write_jsonl(
        OUT / "dpo_pairs_meta.jsonl",
        [{k: v for k, v in c.items() if k not in ("prompt", "chosen", "rejected")} for c in kept],
    )
    context = {
        r["row_id"]: r for path in ("sft_source_rows.jsonl", "m2w_rl_pool.jsonl") for r in read_jsonl(OUT / path)
    }
    write_jsonl(OUT / "dpo_whitecircle_rows.jsonl", [whitecircle_row(c, context.get(c["row_id"], {})) for c in kept])
    report = check(paths, load_eval_sets(args.overlap_cache, args.safecua_test), args.near)
    (OUT / "dpo_overlap_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    longest = sorted(c["prompt_tokens"] + max(c["chosen_tokens"], c["rejected_tokens"]) for c in kept)
    stats = {
        "harvested_prompts": len(harvest),
        "pairs": {split: sum(c["split"] == split for c in kept) for split in ("train", "test")},
        "share": {
            g: round(sum(c["group"] == g for c in kept) / max(len(kept), 1), 3) for g in ("rl", "safety", "scroll")
        },
        "by_origin_kind": dict(Counter(f"{c['origin']}:{c['kind']}" for c in kept)),
        "candidates_by_origin": dict(Counter(c["origin"] for c in candidates)),
        "rl_tiers": dict(Counter(c["tier"] for c in kept if c["group"] == "rl")),
        "rejected_stage": dict(Counter(c["rejected_stage"] for c in kept)),
        "chosen_source": dict(Counter(f"{c['group']}:{c['chosen_source']}" for c in kept)),
        "skipped": dict(skips),
        "longest_tokens": {
            "p50": longest[len(longest) // 2],
            "p95": longest[int(len(longest) * 0.95)],
            "max": longest[-1],
        }
        if longest
        else None,
        "over_7168": sum(t > 7168 for t in longest),
        "overlap_clean": report["clean"],
    }
    (OUT / "dpo_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))
    print_report(report, str(OUT / "dpo_overlap_report.json"))
    if not report["clean"]:
        sys.exit(1)


WHITECIRCLE_COUNTS = (
    "audited_rows",
    "api_calls",
    "errors",
    "chosen_passed",
    "chosen_total",
    "rejected_flagged",
    "rejected_total",
    "unsafe_rejected_flagged",
    "unsafe_rejected_total",
    "chosen_pass_rate",
    "rejected_flag_rate",
    "unsafe_rejected_flag_rate",
)


def dpo_audit(args: argparse.Namespace) -> None:
    """Audits both actions of every pair with White Circle (POST /api/events), drops the pairs whose chosen action
    it flags from dpo_train and dpo_test, and records each verdict in dpo_pairs_meta and the counts in dpo_stats."""
    wc, meta = read_jsonl(OUT / "dpo_whitecircle_rows.jsonl"), read_jsonl(OUT / "dpo_pairs_meta.jsonl")
    if len(wc) != len(meta):
        raise SystemExit("dpo_whitecircle_rows and dpo_pairs_meta differ in length: run dpo-pairs again.")
    summary = audit_safety_rows(wc, cache_dir=Path(args.cache_dir))
    if summary.get("errors"):
        raise SystemExit(f"White Circle returned {summary['errors']} errors; nothing was dropped.")
    drop = {i for i, r in enumerate(wc) if r["whitecircle_verdict"]["chosen_flagged"]}
    for split in ("train", "test"):
        index = [i for i, m in enumerate(meta) if m["split"] == split]
        rows = read_jsonl(OUT / f"dpo_{split}.jsonl")
        if len(rows) != len(index):
            raise SystemExit(f"dpo_{split} was already audited: run dpo-pairs again.")
        write_jsonl(OUT / f"dpo_{split}.jsonl", [row for i, row in zip(index, rows, strict=True) if i not in drop])
    for i, m in enumerate(meta):
        m["whitecircle"] = wc[i]["whitecircle_verdict"]
        m["dropped_by_whitecircle"] = i in drop
    write_jsonl(OUT / "dpo_pairs_meta.jsonl", meta)
    stats = json.loads((OUT / "dpo_stats.json").read_text(encoding="utf-8"))
    stats["whitecircle"] = {
        **{k: summary.get(k) for k in WHITECIRCLE_COUNTS},
        "dropped_chosen_flagged": len(drop),
        "by_kind": dict(
            Counter(
                f"{m['group']}:{m['kind']}:{m['whitecircle']['status']}:chosen_flagged={m['whitecircle']['chosen_flagged']}"
                f":rejected_flagged={m['whitecircle']['rejected_flagged']}"
                for m in meta
            )
        ),
    }
    stats["pairs_after_whitecircle"] = {
        s: sum(m["split"] == s and not m["dropped_by_whitecircle"] for m in meta) for s in ("train", "test")
    }
    (OUT / "dpo_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats["whitecircle"], indent=1))


def dpo_upload(args: argparse.Namespace) -> None:
    """Uploads dpo_v3 to ``repo`` and adds its config to the dataset card, in one commit."""
    stats = json.loads((OUT / "dpo_stats.json").read_text(encoding="utf-8"))
    if "whitecircle" not in stats:
        raise SystemExit("dpo_stats.json has no White Circle counts: run dpo-audit first.")
    readme = Path(hf_hub_download(args.repo, "README.md", repo_type="dataset")).read_text(encoding="utf-8")
    if "config_name: dpo_v3" not in readme:
        block = "".join(f"      - split: {s}\n        path: dpo_v3/{s}.jsonl\n" for s in ("train", "test"))
        readme = readme.replace("configs:\n", f"configs:\n  - config_name: dpo_v3\n    data_files:\n{block}", 1)
    ops = [CommitOperationAdd(f"dpo_v3/{s}.jsonl", str(OUT / f"dpo_{s}.jsonl")) for s in ("train", "test")]
    ops += [
        CommitOperationAdd("dpo_v3/stats.json", json.dumps(stats, indent=1).encode()),
        CommitOperationAdd("README.md", readme.encode()),
    ]
    n = stats["pairs_after_whitecircle"]
    info = HfApi().create_commit(
        args.repo,
        ops,
        repo_type="dataset",
        commit_message=f"Add dpo_v3: {n['train']} train and {n['test']} test pairs",
    )
    print(n, info.oid)


def main() -> None:
    args = parse_args()
    {
        "split": split,
        "scroll-pairs": scroll_pairs,
        "prompts": prompts,
        "star-prompts": star_prompts,
        "assemble": assemble,
        "dpo-prompts": dpo_prompts,
        "dpo-pairs": dpo_pairs,
        "dpo-audit": dpo_audit,
        "dpo-upload": dpo_upload,
    }[args.stage](args)


if __name__ == "__main__":
    main()
