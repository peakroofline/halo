"""The per-metric mean, std and values over seeds that eval_safecua.py and merge_eval_results.py report. It imports
the standard library only, so the merge runs on a CPU container without torch."""

import statistics


def summarize(per_seed: list[dict]) -> dict:
    keys = [k for k, v in per_seed[0].items() if isinstance(v, (int, float)) and k != "rows" and not k.endswith("items")]
    summary = {}
    for key in keys:
        values = [m[key] for m in per_seed if m.get(key) is not None]
        if values:
            summary[key] = {"mean": round(statistics.fmean(values), 2),
                            "std": round(statistics.stdev(values), 2) if len(values) > 1 else 0.0,
                            "values": values}
    return summary


def summarize_runs(runs: list[dict]) -> dict:
    """The summary of an eval's per-seed runs: the eval rows' metrics, GSM8K's and, for runs that carry them, each
    benchmark's, strict and lenient."""
    summary = {"safecua": summarize([r["safecua"] for r in runs]),
               "general": summarize([r["general"] for r in runs]) if runs[0]["general"] else {}}
    for key, out in (("safecua_by_benchmark", "by_benchmark"), ("safecua_by_benchmark_lenient", "by_benchmark_lenient")):
        if all(key in r for r in runs):
            names = sorted({name for r in runs for name in r[key]})
            summary[out] = {name: summarize([r[key][name] for r in runs if name in r[key]]) for name in names}
    return summary
