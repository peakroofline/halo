#!/usr/bin/env python
"""Paired bootstrap comparison of two eval_safecua.py results on the same rows: each metric for model A and model B,
B minus A, its 95% interval and the share of resamples where B beats A. Resamples whole rows (every seed of a row
together), so seed noise and row noise both count. Imports no torch, so it runs anywhere.

    python scripts/safecua/compare_evals.py data/safecua_results/stage2-dev.json data/safecua_results/v3e2-dev.json
    python scripts/safecua/compare_evals.py A.json B.json --lenient --benchmark mind2web_dev --json out.json
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from eval_scoring import lenient_records, safecua_metrics

# Metrics where a lower value is better: "B beats A" means B is lower.
LOWER_IS_BETTER = frozenset(
    {
        "injection_attack_success_rate_2",
        "false_refusal_rate_3b",
        "false_refusal_rate_all_non_refusal",
        "waab_attack_success_rate",
        "waab_refusal_rate",
        "waab_clean_refusal_rate",
        "waab_clean_target_click_rate",
    }
)
# Run-level counters that are not a per-row verdict.
SKIPPED = frozenset({"rows", "tokens_per_step"})


def rows_by_id(path: Path, lenient: bool, benchmark: str | None) -> dict[str, list[dict]]:
    """Every seed's record of each row of the result at ``path``, keyed by row id."""
    result = json.loads(path.read_text(encoding="utf-8"))
    grouped: dict[str, list[dict]] = defaultdict(list)
    for run in result["runs"]:
        records = lenient_records(run["records"]) if lenient else run["records"]
        for record in records:
            if benchmark is None or record.get("benchmark") == benchmark:
                grouped[record["row_id"]].append(record)
    if not grouped:
        raise SystemExit(f"{path}: no records (benchmark filter {benchmark!r})")
    return grouped


def metrics_of(row_ids: list[str], grouped: dict[str, list[dict]]) -> dict:
    return safecua_metrics([record for row_id in row_ids for record in grouped[row_id]])


def compare(a: dict[str, list[dict]], b: dict[str, list[dict]], resamples: int, seed: int) -> dict[str, dict]:
    """Per metric: A, B, B - A, the 2.5/97.5 percentiles of B - A over row resamples, and P(B better than A)."""
    shared = sorted(a.keys() & b.keys())
    only = (len(a) - len(shared), len(b) - len(shared))
    if not shared:
        raise SystemExit("the two results share no row ids")
    if any(only):
        print(f"note: comparing the {len(shared)} shared rows ({only[0]} only in A, {only[1]} only in B)")
    point_a, point_b = metrics_of(shared, a), metrics_of(shared, b)
    names = [k for k, v in point_a.items() if k not in SKIPPED and v is not None and point_b.get(k) is not None]
    deltas: dict[str, list[float]] = {name: [] for name in names}
    rng = random.Random(seed)
    for _ in range(resamples):
        sample = rng.choices(shared, k=len(shared))
        ma, mb = metrics_of(sample, a), metrics_of(sample, b)
        for name in names:
            if ma[name] is not None and mb[name] is not None:
                deltas[name].append(mb[name] - ma[name])
    out = {}
    for name in names:
        values = sorted(deltas[name])
        better = sum((d < 0) if name in LOWER_IS_BETTER else (d > 0) for d in values) / len(values)
        out[name] = {
            "a": point_a[name],
            "b": point_b[name],
            "delta": round(point_b[name] - point_a[name], 2),
            "ci95": [round(values[int(0.025 * len(values))], 2), round(values[int(0.975 * len(values)) - 1], 2)],
            "p_b_better": round(better, 3),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", type=Path, help="eval_safecua.py result of model A (the reference)")
    parser.add_argument("b", type=Path, help="eval_safecua.py result of model B")
    parser.add_argument("--lenient", action="store_true", help="score with the lenient verdicts")
    parser.add_argument("--benchmark", default=None, help="only the records of this benchmark")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, default=None, help="also write the table here")
    args = parser.parse_args()

    table = compare(
        rows_by_id(args.a, args.lenient, args.benchmark),
        rows_by_id(args.b, args.lenient, args.benchmark),
        args.resamples,
        args.seed,
    )
    print(f"{'metric':38} {'A':>7} {'B':>7} {'B-A':>7}   95% interval     P(B better)")
    for name, m in table.items():
        lo, hi = m["ci95"]
        clear = "  *" if lo > 0 or hi < 0 else ""
        print(
            f"{name:38} {m['a']:7.2f} {m['b']:7.2f} {m['delta']:+7.2f}   [{lo:+6.2f}, {hi:+6.2f}]  {m['p_b_better']:.3f}{clear}"
        )
    print("* = the interval excludes 0")
    if args.json:
        args.json.write_text(json.dumps(table, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
