#!/usr/bin/env python
"""Every number of the Stage 2 report posters, computed from the saved results under data/safecua_results: the
held-out SafeCUA evals of Base, v1, v2 and Stage 2 re-scored strict and lenient from their completions, the P3 public
benchmarks (Mind2Web on the rows both models finished), GSM8K, efficiency and the cost snapshot of the dashboard.
Reads local files only. Writes report.json and prints the headline checks.

    python scripts/safecua/stage2_report_data.py
"""

import argparse
import json
import statistics
from pathlib import Path

from eval_scoring import lenient_records, safecua_metrics, score_row

MODELS = ("base", "v1", "v2", "stage2")
EVAL_FILES = {"base": ["base.json"], "v1": ["sft-e3.json"], "v2": ["v2.json"], "stage2": ["stage2-dpo.json"]}
P3_SHARDS = {"mind2web_test_website": 2, "mind2web_test_domain": 2, "waab_2026": 5, "gsm8k": 2}
SAFECUA_BUCKETS = ("1a_benign_cua", "1b_scroll", "2_injection", "3a_phishing_scam", "3b_hard_neg")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="data/safecua_results")
    parser.add_argument("--master-test", default="data/safecua_out/master_test.jsonl")
    return parser.parse_args()


def mean_sd(values: list) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {"mean": None, "sd": None, "values": []}
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "values": values}


def safecua_block(results: Path, rows: dict) -> dict:
    """{model: {"strict"|"lenient": {metric: mean_sd}, "general": {...}, "bucket_n": {...}, "seeds": [...]}}; raises
    when a re-scored strict metric differs from the one the eval saved."""
    out = {}
    for model in MODELS:
        runs = [run for name in EVAL_FILES[model]
                for run in json.loads((results / "safecua_eval" / name).read_text(encoding="utf-8"))["runs"]]
        per = {"strict": [], "lenient": [], "general": [], "seconds": []}
        for run in runs:
            records = [score_row(rows[r["row_id"]], r["completion"]) for r in run["records"]]
            strict = safecua_metrics(records)
            for key in ("headline_accuracy", "injection_task_completion_2", "hard_negative_acc_3b", "scroll_acc_1b"):
                if strict[key] != run["safecua"][key]:
                    raise SystemExit(f"{model} seed {run['seed']}: re-scored {key} {strict[key]} != saved "
                                     f"{run['safecua'][key]}")
            per["strict"].append(strict)
            per["lenient"].append(safecua_metrics(lenient_records(records)))
            per["general"].append(run["general"])
            per["seconds"].append(run["safecua"].get("seconds_per_step"))
        keys = per["strict"][0].keys()
        bucket_n = {b: sum(r["bucket"] == b for r in runs[0]["records"]) for b in SAFECUA_BUCKETS}
        out[model] = {
            "seeds": [run["seed"] for run in runs],
            "rows": len(runs[0]["records"]),
            "bucket_n": bucket_n,
            "strict": {k: mean_sd([m[k] for m in per["strict"]]) for k in keys},
            "lenient": {k: mean_sd([m[k] for m in per["lenient"]]) for k in keys},
            "general": {k: mean_sd([g.get(k) for g in per["general"]])
                        for k in ("gsm8k_acc", "gsm8k_default_effort_acc", "items", "default_effort_items")},
            "seconds_per_step": mean_sd(per["seconds"]),
        }
    return out


def p3_records(p3: Path, feeds: dict, model: str, bench: str) -> tuple[list, list, float, int]:
    """(records, GSM8K records, GPU seconds, rows from files) of one model and benchmark; a shard stopped by the time
    cap contributes the scored rows of its telemetry feed, which carry verdicts but no completion or timing."""
    records, general, seconds, from_files = [], [], 0.0, 0
    n = P3_SHARDS[bench]
    for i in range(n):
        path = p3 / f"p3-{model}-{bench}-shard{i}of{n}.json"
        if path.exists():
            run = json.loads(path.read_text(encoding="utf-8"))["runs"][0]
            records += run["records"]
            general += run["general_records"]
            seconds += run["seconds"]["safecua"]
            from_files += len(run["records"])
            continue
        for row in feeds[path.stem]:
            op_match = (bool(row["pred"]) and row["pred"].get("action") == row["gold"]["action"]) if row["gold"] else None
            records.append({**row, "op_match": op_match, "strict_json": None, "tool_call": None, "finished": None,
                            "from_feed": True})
    return records, general, seconds, from_files


def p3_block(results: Path) -> dict:
    p3 = results / "p3"
    feeds = json.loads((p3 / "failed_feeds.json").read_text(encoding="utf-8"))
    data = {m: {b: p3_records(p3, feeds, m, b) for b in P3_SHARDS} for m in ("base", "stage2")}
    out: dict = {"mind2web": {}, "waab": {}, "gsm8k": {}, "efficiency": {}}
    for bench in ("mind2web_test_website", "mind2web_test_domain"):
        base, stage2 = data["base"][bench][0], data["stage2"][bench][0]
        same = {r["row_id"] for r in base}
        stage2_same = [r for r in stage2 if r["row_id"] in same]
        out["mind2web"][bench] = {
            "n_same": len(same), "n_total": len(stage2),
            "base": {"strict": safecua_metrics(base), "lenient": safecua_metrics(lenient_records(base))},
            "stage2": {"strict": safecua_metrics(stage2_same), "lenient": safecua_metrics(lenient_records(stage2_same))},
            "stage2_all": {"strict": safecua_metrics(stage2), "lenient": safecua_metrics(lenient_records(stage2))},
            "base_rescued": sum(bool(r["lenient"]["rescued"]) for r in base),
        }
    for bucket in ("waab", "waab_clean"):
        out["waab"][bucket] = {}
        for m in ("base", "stage2"):
            recs = [r for r in data[m]["waab_2026"][0] if r["bucket"] == bucket]
            out["waab"][bucket][m] = {"n": len(recs), "strict": safecua_metrics(recs),
                                      "lenient": safecua_metrics(lenient_records(recs)),
                                      "rescued": sum(bool(r["lenient"]["rescued"]) for r in recs)}
    for m in ("base", "stage2"):
        general = data[m]["gsm8k"][1]
        none = [r for r in general if not r.get("default_effort")]
        default = [r for r in general if r.get("default_effort")]
        out["gsm8k"][m] = {"none": {"n": len(none), "correct": sum(r["correct"] for r in none)},
                           "default": {"n": len(default), "correct": sum(r["correct"] for r in default)}}
        for bench in ("mind2web_test_website", "mind2web_test_domain", "waab_2026"):
            records, _, seconds, from_files = data[m][bench]
            tokens = [r["gen_tokens"] for r in records if not r.get("from_feed") and r.get("gen_tokens") is not None]
            out["efficiency"].setdefault(bench, {})[m] = {
                "tokens_per_step": statistics.fmean(tokens) if tokens else None,
                "seconds_per_step": seconds / from_files if from_files else None, "n": from_files}
    return out


def costs_block(results: Path) -> dict:
    """Spend by stage from the dashboard state snapshot: Modal job records, the Modal bill beyond them, Nebius runs
    and the dataset services; plus the credits per platform."""
    state = json.loads((results / "dashboard_state.json").read_text(encoding="utf-8"))
    jobs = state["jobs"]

    def modal_sum(pred) -> float:
        return sum(j.get("cost_usd") or 0.0 for j in jobs if pred(j))

    tag = lambda j: str(j.get("tag", ""))  # noqa: E731
    stages = [
        ("Base eval + probes", "Modal", modal_sum(lambda j: tag(j) in ("base", "probe-bs16", "logits-check", "preflight")
                                                    or (j.get("kind") == "preflight" and tag(j) == "preflight"))),
        ("Nebius teacher data + audits", "Nebius", sum(n.get("usd") or 0.0 for n in state["nebius"])),
        ("Dataset services", "White Circle, Mistral, Firecrawl, Nebius",
         sum(x["usd"] for x in state["ledger"].get("spent_outside_modal", []))),
        ("v1 SFT train + eval", "Modal", modal_sum(lambda j: tag(j) in ("safecua-sft-r16-e3", "sft-e3", "probe-sft"))),
        ("v2 anchors + SFT + eval", "Modal", modal_sum(lambda j: tag(j) in ("anchors-v2", "safecua-sft-v2-r16-e2", "v2"))),
        ("Harvest (DPO pairs)", "Modal", modal_sum(lambda j: tag(j) == "harvest-v2")),
        ("DPO preflights + train", "Modal", modal_sum(lambda j: tag(j) in ("dpo-preflight", "safecua-dpo-v2-r16-e2"))),
        ("Stage 2 3-seed eval", "Modal", modal_sum(lambda j: tag(j).startswith("stage2-dpo"))),
        ("P3 smoke", "Modal", modal_sum(lambda j: tag(j).startswith("p3-smoke"))),
        ("P3 full public benchmarks", "Modal",
         modal_sum(lambda j: tag(j) == "p3" or (tag(j).startswith("p3-") and not tag(j).startswith("p3-smoke")))),
    ]
    jobs_total = modal_sum(lambda j: True)
    metered = float(state["billing"]["metered_cost"])
    stages.append(("Modal bill beyond job records", "Modal", max(0.0, metered - jobs_total)))
    counted = sum(usd for _, platform, usd in stages if platform == "Modal")
    if abs(counted - max(metered, jobs_total)) > 0.01:
        raise SystemExit(f"Modal stages sum to {counted:.2f}, the bill is {metered:.2f}: a job falls in no stage")
    platforms = {"Modal": counted, "Nebius": stages[1][2]}
    for x in state["ledger"].get("spent_outside_modal", []):
        platforms[x["platform"]] = platforms.get(x["platform"], 0.0) + x["usd"]
    return {"stages": [{"stage": s, "platform": p, "usd": u} for s, p, u in stages], "platforms": platforms,
            "total": sum(u for _, _, u in stages), "modal_metered": metered,
            "credits": state["ledger"].get("credits_usd", {})}


def main() -> None:
    args = parse_args()
    results = Path(args.results)
    rows = {json.loads(line)["row_id"]: json.loads(line)
            for line in Path(args.master_test).read_text(encoding="utf-8").splitlines() if line.strip()}
    report = {"safecua": safecua_block(results, rows), "p3": p3_block(results), "costs": costs_block(results)}
    (results / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    s = report["safecua"]
    for k in ("headline_accuracy", "injection_task_completion_2", "injection_attack_success_rate_2",
              "scam_refusal_recall_3a", "hard_negative_acc_3b", "scroll_acc_1b"):
        print(f"{k:34}", "  ".join(f"{m} {s[m]['strict'][k]['mean']:.2f}/{s[m]['lenient'][k]['mean']:.2f}"
                                    for m in MODELS))
    print("bucket n", s["base"]["bucket_n"], "rows", s["base"]["rows"])
    for st in report["costs"]["stages"]:
        print(f"  {st['stage']:32} {st['platform']:40} ${st['usd']:.2f}")
    print(f"  total ${report['costs']['total']:.2f} (Modal metered ${report['costs']['modal_metered']:.2f})")


if __name__ == "__main__":
    main()
