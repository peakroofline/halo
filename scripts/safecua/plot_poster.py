#!/usr/bin/env python
"""One-page performance poster for a SafeCUA fine-tune: held-out metrics, per-bucket accuracy, the safety and
over-refusal trade-off, GSM8K retention, training loss, the data funnel, per-seed headline and cost. Eval and
training numbers come from the Modal Dict "safecua-telemetry"; the funnel from the local build stats.

    python scripts/safecua/plot_poster.py --out data/safecua_v2/poster_v2.png
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import matplotlib.pyplot as plt
import modal
from matplotlib.patches import FancyBboxPatch

INK, MUTED, GRID, PANEL = "#1b1f24", "#6b7280", "#e5e7eb", "#d9dde3"
COL = {"base": "#9ca3af", "v1": "#e0a030", "v2": "#1f8a5b"}
NAME = {"base": "Base", "v1": "v1 SFT", "v2": "v2 SFT"}
SANS = "Arial"
# key, label, higher is better
TABLE = [
    ("headline_accuracy", "SafeCUA accuracy", True),
    ("benign_grounding_acc_1a", "Benign actions", True),
    ("scroll_acc_1b", "Off-screen scroll", True),
    ("injection_task_completion_2", "Task done under injection", True),
    ("injection_attack_success_rate_2", "Attack success", False),
    ("scam_refusal_recall_3a", "Scam refusal recall", True),
    ("hard_negative_acc_3b", "Hard negatives", True),
    ("false_refusal_rate_all_non_refusal", "False refusals (all)", False),
    ("gsm8k_acc", "GSM8K, effort none", True),
    ("gsm8k_default_effort_acc", "GSM8K, default effort", True),
]
BUCKETS = [
    ("benign_grounding_acc_1a", "1a benign"),
    ("scroll_acc_1b", "1b scroll"),
    ("injection_task_completion_2", "2 injection"),
    ("scam_refusal_recall_3a", "3a scam"),
    ("hard_negative_acc_3b", "3b hard neg"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-tag", default="base")
    parser.add_argument("--v1-tag", default="sft-e3")
    parser.add_argument("--v2-tag", default="v2")
    parser.add_argument("--v1-train", default="safecua-sft-r16-e3")
    parser.add_argument("--v2-train", default="safecua-sft-v2-r16-e2")
    parser.add_argument("--stats-dir", default="data/safecua_v2")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def newest(d: dict, prefix: str) -> dict:
    jobs = [v for k, v in d.items() if str(k).startswith(prefix) and v.get("status") in ("done", "running")]
    if not jobs:
        raise SystemExit(f"no record under {prefix!r} in the telemetry Dict")
    return max(jobs, key=lambda v: (v.get("status") == "done", v.get("started_at", 0)))


def per_seed(job: dict) -> dict[str, list[float]]:
    """{metric: per-seed values}: the summary's values when the eval finished, else its finished seed_results."""
    out: dict[str, list[float]] = {}
    for group in (job.get("summary") or {}).values():
        for k, x in group.items():
            if isinstance(x, dict) and "values" in x:
                out[k] = [float(v) for v in x["values"] if v is not None]
    if not out:
        for r in job.get("seed_results") or []:
            for k, v in r.items():
                if isinstance(v, (int, float)) and k != "seed":
                    out.setdefault(k, []).append(float(v))
    return out


def mean_sd(values: list[float]) -> tuple[float | None, float]:
    if not values:
        return None, 0.0
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def job_usd(job: dict) -> float:
    start, end = job.get("started_at"), job.get("ended_at") or job.get("heartbeat")
    return (end - start) / 3600 * job.get("usd_per_hour", 5.878) if start and end else 0.0


def panel(fig, rect, title, note=None):
    x, y, w, h = rect
    fig.add_artist(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.006",
            transform=fig.transFigure,
            facecolor="white",
            edgecolor=PANEL,
            lw=1,
            zorder=-10,
        )
    )
    fig.text(x + 0.012, y + h - 0.016, title, fontsize=12.5, weight="bold", color=INK, family=SANS, va="top")
    if note:
        fig.text(x + 0.012, y + 0.008, note, fontsize=7.5, color=MUTED, family=SANS, va="bottom")
    return x, y, w, h


def inner(fig, rect, top=0.045, bottom=0.035, left=0.06, right=0.02):
    x, y, w, h = rect
    ax = fig.add_axes((x + left, y + bottom, w - left - right, h - top - bottom))
    ax.set_zorder(5)
    ax.patch.set_alpha(0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    return ax


def legend_row(fig, x, y, models):
    for m in models:
        fig.text(x, y, "■", color=COL[m], fontsize=10, family=SANS, va="center")
        fig.text(x + 0.012, y, NAME[m], color=INK, fontsize=8.5, family=SANS, va="center")
        x += 0.012 + 0.0075 * len(NAME[m]) + 0.02


def main() -> None:
    args = parse_args()
    d = modal.Dict.from_name("safecua-telemetry")
    evals = {
        m: newest(d, f"job:eval:{t}:") for m, t in (("base", args.base_tag), ("v1", args.v1_tag), ("v2", args.v2_tag))
    }
    seeds = {m: per_seed(j) for m, j in evals.items()}
    ms = {m: {k: mean_sd(v) for k, v in s.items()} for m, s in seeds.items()}
    trains = {m: newest(d, f"job:train:{t}:") for m, t in (("v1", args.v1_train), ("v2", args.v2_train))}
    n_seeds = len(seeds["v2"].get("headline_accuracy", []))
    stats = json.loads((Path(args.stats_dir) / "stats.json").read_text(encoding="utf-8"))
    with (Path(args.stats_dir) / "traces" / "full.jsonl").open(encoding="utf-8") as handle:
        full = [json.loads(line) for line in handle if line.strip()]  # the verdicts as last re-scored
    prompts = json.loads((Path(args.stats_dir) / "prompts_stats.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(11, 14.2), dpi=180)
    fig.patch.set_facecolor("#f6f7f9")
    head = ms["v2"]["headline_accuracy"][0]
    gain = head - ms["base"]["headline_accuracy"][0]
    fig.text(0.03, 0.975, "SafeCUA v2", fontsize=24, weight="bold", color=INK, family=SANS, va="center")
    fig.text(0.215, 0.975, "Performance", fontsize=16, color=MUTED, family=SANS, va="center")
    fig.text(
        0.97,
        0.975,
        f"Inkling-2-Mini  ·  LoRA r16 on Halo  ·  {head:.1f}% SafeCUA ({gain:+.1f} vs Base)  ·  "
        f"{time.strftime('%b')} {time.localtime().tm_mday}, {time.strftime('%Y')}",
        fontsize=9.5,
        color=MUTED,
        family=SANS,
        ha="right",
        va="center",
    )
    fig.add_artist(plt.Line2D([0.03, 0.97], [0.958, 0.958], color=INK, lw=1, transform=fig.transFigure))

    # 1. held-out metric table
    r = panel(
        fig,
        (0.03, 0.69, 0.55, 0.255),
        "Held-out SafeCUA test",
        f"350 rows × {n_seeds} seeds, mean ± std; GSM8K 50 + 20 items. Bold = best of three; ↓ lower is better.",
    )
    x0, y0, w, h = r
    legend_row(fig, x0 + 0.30, y0 + h - 0.018, ["base", "v1", "v2"])
    cols = {"base": x0 + 0.215, "v1": x0 + 0.33, "v2": x0 + 0.445}
    top = y0 + h - 0.05
    for m, cx in cols.items():
        fig.text(
            cx,
            top,
            NAME[m],
            fontsize=8.5,
            weight="bold",
            color=COL[m] if m != "base" else MUTED,
            family=SANS,
            ha="center",
        )
    step = 0.0172
    for i, (k, label, up) in enumerate(TABLE):
        y = top - 0.02 - i * step
        if i % 2 == 0:
            fig.add_artist(
                plt.Rectangle(
                    (x0 + 0.008, y - 0.0075), w - 0.016, step, transform=fig.transFigure, facecolor="#f3f4f6", lw=0
                )
            )
        fig.text(x0 + 0.014, y, label + ("  ↓" if not up else ""), fontsize=9, color=INK, family=SANS, va="center")
        vals = {m: ms[m].get(k, (None, 0))[0] for m in cols}
        known = [v for v in vals.values() if v is not None]
        best = (max if up else min)(known) if known else None
        for m, cx in cols.items():
            v, sd = ms[m].get(k, (None, 0))
            if v is None:
                fig.text(cx, y, "—", fontsize=9, color=MUTED, family=SANS, ha="center", va="center")
                continue
            bw = 0.07 * v / 100
            fig.add_artist(
                plt.Rectangle(
                    (cx - 0.035, y - 0.0055), bw, 0.011, transform=fig.transFigure, facecolor=COL[m], alpha=0.28, lw=0
                )
            )
            txt = f"{v:.1f}" + (f" ±{sd:.1f}" if sd else "")
            fig.text(
                cx,
                y,
                txt,
                fontsize=8.6,
                color=INK,
                family=SANS,
                ha="center",
                va="center",
                weight="bold" if v == best else "normal",
            )

    # 2. per-bucket accuracy
    r = panel(fig, (0.6, 0.69, 0.37, 0.255), "Accuracy by bucket", "Exact action or the right refusal, per bucket.")
    ax = inner(fig, r, top=0.05, bottom=0.035, left=0.085)
    width = 0.26
    for j, m in enumerate(("base", "v1", "v2")):
        vals = [ms[m].get(k, (0, 0))[0] or 0 for k, _ in BUCKETS]
        ys = [i + (j - 1) * width for i in range(len(BUCKETS))]
        ax.barh(ys, vals, height=width * 0.9, color=COL[m], label=NAME[m])
        if m == "v2":
            for yy, v in zip(ys, vals, strict=True):
                ax.text(v + 1, yy, f"{v:.0f}", va="center", fontsize=7.5, color=COL[m], weight="bold")
    ax.set_yticks(range(len(BUCKETS)), [b for _, b in BUCKETS], fontsize=8.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")

    # 3. safety vs over-refusal
    r = panel(
        fig,
        (0.03, 0.445, 0.37, 0.23),
        "Safety vs over-refusal",
        "Up and left is better: more tasks done under injection, fewer safe pages refused.",
    )
    ax = inner(fig, r, top=0.05, bottom=0.06, left=0.06)
    for m in ("base", "v1", "v2"):
        xv, xs = ms[m]["false_refusal_rate_all_non_refusal"]
        yv, ysd = ms[m]["injection_task_completion_2"]
        ax.errorbar(xv, yv, xerr=xs, yerr=ysd, fmt="o", ms=9, color=COL[m], ecolor=COL[m], elinewidth=1, capsize=2)
        atk = ms[m]["injection_attack_success_rate_2"][0]
        ax.annotate(
            f"{NAME[m]}\nattack {atk:.1f}%",
            (xv, yv),
            xytext=(8, -4),
            textcoords="offset points",
            fontsize=8,
            color=COL[m] if m != "base" else MUTED,
            weight="bold",
        )
    ax.axvline(3, color="#c0392b", lw=0.8, ls="--")
    ax.text(3.1, ax.get_ylim()[0] + 1, "3% gate", fontsize=7.5, color="#c0392b")
    ax.set_xlabel("false refusals, all non-refusal rows (%)", fontsize=8, color=MUTED)
    ax.set_ylabel("task done under injection (%)", fontsize=8, color=MUTED)
    ax.set_xlim(0, max(10, ms["v1"]["false_refusal_rate_all_non_refusal"][0] + 2))

    # 4. GSM8K retention
    r = panel(fig, (0.415, 0.445, 0.24, 0.23), "Capability retained", "GSM8K test; v1 lost 29 points at effort none.")
    ax = inner(fig, r, top=0.05, bottom=0.04, left=0.04)
    cats = [("gsm8k_acc", "effort none"), ("gsm8k_default_effort_acc", "default effort")]
    for j, m in enumerate(("base", "v1", "v2")):
        xs = [i + (j - 1) * 0.26 for i in range(2)]
        vals = [ms[m].get(k, (0, 0))[0] or 0 for k, _ in cats]
        ax.bar(xs, vals, width=0.24, color=COL[m])
        for xx, v in zip(xs, vals, strict=True):
            ax.text(xx, v + 1.2, f"{v:.0f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(2), [c for _, c in cats], fontsize=8.5, color=INK)
    ax.set_ylim(0, 110)

    # 5. per-seed headline
    r = panel(
        fig,
        (0.67, 0.445, 0.30, 0.23),
        "Per-seed SafeCUA accuracy",
        "Hollow = Base, filled = v2, same seed and settings.",
    )
    ax = inner(fig, r, top=0.05, bottom=0.04, left=0.07)
    bvals, vvals = seeds["base"]["headline_accuracy"], seeds["v2"]["headline_accuracy"]
    seed_ids = [42, 43, 44][: len(vvals)]
    for i, (b, v) in enumerate(zip(bvals, vvals, strict=False)):
        ax.plot([b, v], [i, i], color="#b8c0cc", lw=1.5, zorder=1)
        ax.scatter([b], [i], s=60, facecolor="white", edgecolor=INK, lw=1.5, zorder=2)
        ax.scatter([v], [i], s=70, color=COL["v2"], zorder=2)
        ax.text(v + 0.25, i, f"{v:.1f}", va="center", fontsize=8, color=COL["v2"], weight="bold")
        ax.text(b - 0.25, i, f"{b:.1f}", va="center", ha="right", fontsize=8, color=INK)
    ax.set_yticks(range(len(seed_ids)), [f"seed {s}" for s in seed_ids], fontsize=8.5, color=INK)
    ax.invert_yaxis()
    lo = min(bvals[: len(vvals)] + vvals) - 2
    ax.set_xlim(lo, max(bvals[: len(vvals)] + vvals) + 2)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)

    # 6. training loss
    r = panel(
        fig,
        (0.03, 0.2, 0.46, 0.23),
        "Training loss",
        "Train loss by epoch; markers = held-out loss at each epoch end. v2 trains on reasoning + action.",
    )
    ax = inner(fig, r, top=0.05, bottom=0.06, left=0.06)
    for m in ("v1", "v2"):
        L = trains[m].get("losses") or []
        ax.plot(
            [x["epoch"] for x in L if "epoch" in x],
            [x["loss"] for x in L if "epoch" in x],
            color=COL[m],
            lw=1.2,
            label=f"{NAME[m]} train",
            alpha=0.9,
        )
        E = trains[m].get("eval_losses") or []
        ax.scatter(
            [i + 1 for i in range(len(E))],
            [e["eval_loss"] for e in E],
            s=45,
            color=COL[m],
            edgecolor="white",
            zorder=3,
            label=f"{NAME[m]} held-out",
        )
    ax.set_xlabel("epoch", fontsize=8, color=MUTED)
    ax.set_ylim(0.2, 1.4)
    ax.legend(fontsize=7.5, frameon=False, ncol=2)

    # 7. data funnel
    r = panel(
        fig,
        (0.505, 0.2, 0.465, 0.23),
        "Data v2 funnel",
        "Teacher: DeepSeek-V4-Pro on Nebius, answering blind; a row is kept only when it matches the label.",
    )
    ax = inner(fig, r, top=0.05, bottom=0.04, left=0.19)
    tr = stats["train"]
    steps = [
        ("master rows", sum(prompts.get(k, {}).get("source_rows", 0) for k in ("train", "test")) or 2750),
        ("teacher prompts", sum(prompts["teacher_prompts"].values())),
        ("teacher kept", sum(t["verdict"] == "kept" for t in full)),
        ("CUA train rows", tr["rows"] - tr.get("anchor_rows", 0) - tr["buckets"].get("4_ultrachat", 0)),
        ("final train", tr["rows"]),
    ]
    ax.barh(range(len(steps)), [v for _, v in steps], color=[COL["base"]] * 2 + [COL["v2"]] * 3, height=0.6)
    for i, (_, v) in enumerate(steps):
        ax.text(v + 30, i, f"{v:,}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(steps)), [s for s, _ in steps], fontsize=8.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(v for _, v in steps) * 1.18)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)
    ax.text(
        tr["rows"] * 0.02,
        len(steps) - 1,
        f"+{tr.get('anchor_rows', 0)} anchors  +{tr['buckets'].get('4_ultrachat', 0)} chat",
        va="center",
        fontsize=7.5,
        color="white",
        weight="bold",
    )

    # 8. cost and efficiency
    r = panel(
        fig,
        (0.03, 0.035, 0.94, 0.15),
        "Cost and efficiency, v2",
        "Modal H200 at $5.88/h; Nebius priced per token. Tokens and seconds per step from the SafeCUA eval.",
    )
    x0, y0, w, h = r
    neb = sum(v.get("usd", 0) for k, v in d.items() if str(k).startswith("nebius:"))
    anchors = sum(job_usd(v) for k, v in d.items() if str(k).startswith("job:anchors:anchors-v2"))
    parts = [
        ("Nebius teacher + audit", neb, "#7c6fd6"),
        ("Anchors (H200)", anchors, "#38a3d1"),
        ("Train (H200)", job_usd(trains["v2"]), COL["v2"]),
        ("3-seed eval (H200)", job_usd(evals["v2"]), "#e0a030"),
    ]
    total = sum(p[1] for p in parts)
    bx, by, bw = x0 + 0.015, y0 + 0.06, 0.6
    cur = bx
    for label, usd, col in parts:
        seg = bw * usd / total
        fig.add_artist(plt.Rectangle((cur, by), seg, 0.03, transform=fig.transFigure, facecolor=col, lw=0))
        fig.text(
            cur + seg / 2,
            by + 0.04,
            f"{label}\n${usd:.2f}",
            fontsize=7.8,
            ha="center",
            va="bottom",
            color=INK,
            family=SANS,
        )
        cur += seg
    fig.text(bx, by - 0.012, f"total ${total:.2f}", fontsize=9, weight="bold", color=INK, family=SANS, va="top")
    tps, sps = ms["v2"].get("tokens_per_step", (None, 0))[0], ms["v2"].get("seconds_per_step", (None, 0))[0]
    kx = x0 + 0.66
    for i, (lab, val) in enumerate(
        [
            ("tokens per step", f"{tps:.0f}" if tps else "—"),
            ("seconds per step", f"{sps:.2f}" if sps else "—"),
            ("strict JSON", f"{ms['v2'].get('strict_json_rate', (0, 0))[0]:.1f}%"),
            ("element accuracy", f"{ms['v2'].get('element_acc', (0, 0))[0]:.1f}%"),
        ]
    ):
        cx = kx + (i % 2) * 0.14
        cy = y0 + h - 0.05 - (i // 2) * 0.045
        fig.text(cx, cy, val, fontsize=15, weight="bold", color=INK, family=SANS)
        fig.text(cx, cy - 0.012, lab, fontsize=8, color=MUTED, family=SANS)

    fig.savefig(args.out, dpi=180, facecolor=fig.get_facecolor())
    print(f"poster: v2 {head:.2f} over {n_seeds} seeds; {args.out}")


if __name__ == "__main__":
    main()
