#!/usr/bin/env python
"""One eval result from eval_safecua.py results of the same model, adapter, eval file and generation settings: one
result per seed, or the shards (--shard i/N) of each seed, whose records it joins and scores again. Prints one
``MERGED {json}`` line with the summary and the per-seed headline lines. Imports no torch, so it runs on a CPU container.

    python scripts/safecua/merge_eval_results.py --output /mnt/halo/eval/stage2-dpo.json \
        /mnt/halo/eval/stage2-dpo-seed42.json /mnt/halo/eval/stage2-dpo-seed43.json /mnt/halo/eval/stage2-dpo-seed44.json
    python scripts/safecua/merge_eval_results.py --output /mnt/halo/eval/p3-base-waab_2026.json \
        /mnt/halo/eval/p3-base-waab_2026-shard0of2.json /mnt/halo/eval/p3-base-waab_2026-shard1of2.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from eval_scoring import general_metrics, lenient_by_benchmark, metrics_by_benchmark, safecua_metrics
from eval_summary import summarize_runs

SAME = ("model", "adapter", "adapter_subfolder", "dataset", "eval_file", "generation")


def join_shards(seed: int, shards: list[tuple[str, dict]]) -> dict:
    """The run of ``seed`` from its shard runs, given as (shard, run): records joined and scored again, seconds summed
    over the shards (GPU seconds); raises unless the shards are 0..N-1 of one N, each once, with no row twice."""
    counts = {shard.split("/")[1] for shard, _ in shards}
    indices = sorted(int(shard.split("/")[0]) for shard, _ in shards)
    if len(counts) != 1 or indices != list(range(int(next(iter(counts))))):
        raise SystemExit(f"seed {seed}: the shards {sorted(s for s, _ in shards)} are not 0..N-1 of one N")
    runs = [run for _, run in shards]
    records = [r for run in runs for r in run["records"]]
    ids = [r["row_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"seed {seed}: {len(ids) - len(set(ids))} rows appear in two shards")
    general_records = [r for run in runs for r in run["general_records"]]
    cua_seconds = sum(run["seconds"]["safecua"] for run in runs)
    safecua = safecua_metrics(records)
    safecua["seconds_per_step"] = round(cua_seconds / len(records), 3) if records else None
    return {"seed": seed, "safecua": safecua, "general": general_metrics(general_records),
            "safecua_by_benchmark": metrics_by_benchmark(records),
            **lenient_by_benchmark(records),
            "seconds": {"safecua": round(cua_seconds, 1), "total": round(sum(r["seconds"]["total"] for r in runs), 1),
                        "wall": max(r["seconds"]["total"] for r in runs)},
            "shards": len(runs), "records": records, "general_records": general_records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    parts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.parts]
    for key in SAME:
        values = {json.dumps(part.get(key), sort_keys=True) for part in parts}
        if len(values) > 1:
            raise SystemExit(f"the results differ in {key}: {sorted(values)}")
    by_seed: dict[int, list[tuple[str, dict]]] = defaultdict(list)
    for part in parts:
        for run in part["runs"]:
            by_seed[run["seed"]].append((part.get("shard") or "0/1", run))
    runs = []
    for seed, shards in sorted(by_seed.items()):
        if len(shards) == 1 and shards[0][0] == "0/1":
            runs.append(shards[0][1])
        else:
            runs.append(join_shards(seed, shards))
    result = {
        **{key: parts[0].get(key) for key in (*SAME, "lora_modules")},
        "seeds": [r["seed"] for r in runs],
        "summary": summarize_runs(runs),
        "load_seconds": max(part["load_seconds"] for part in parts),
        "total_seconds": max(part["total_seconds"] for part in parts),
        "merged_from": args.parts,
        "runs": runs,
    }
    Path(args.output).write_text(json.dumps(result, indent=1), encoding="utf-8")
    seed_lines = [{"seed": r["seed"], **r["safecua"], **r["general"], "seconds": r["seconds"]} for r in runs]
    print("MERGED " + json.dumps({"summary": result["summary"], "seed_results": seed_lines}), flush=True)


if __name__ == "__main__":
    main()
