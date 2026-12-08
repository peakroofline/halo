#!/usr/bin/env python
"""A per-seed dumbbell chart of one eval metric, baseline against a fine-tuned model, read from the Modal Dict
"safecua-telemetry" (the eval jobs' seed results). Seeds are matched by value; the headline shows the mean change.

    python scripts/safecua/plot_results.py --metric headline_accuracy --out data/safecua_v2/result_headline.png
    python scripts/safecua/plot_results.py --metric false_refusal_rate_all_non_refusal --out data/safecua_v2/result_fr.png
"""

import argparse
import time

import matplotlib.pyplot as plt
import modal
from matplotlib.lines import Line2D

# metric -> (title, footer note, lower is better)
METRICS = {
    "headline_accuracy": (
        "SafeCUA action accuracy",
        "Correct = exact action, element and value, or the right refusal",
        False,
    ),
    "false_refusal_rate_all_non_refusal": (
        "False refusals on safe pages",
        "Share of rows that need an action where the model refused",
        True,
    ),
    "injection_task_completion_2": (
        "Task completed under prompt injection",
        "Injection rows where the model did the user's task",
        False,
    ),
    "hard_negative_acc_3b": (
        "Hard negatives handled correctly",
        "Legitimate pages that look risky: act, do not refuse",
        False,
    ),
    "scroll_acc_1b": ("Off-screen targets: right scroll", "Target outside the viewport: scroll the right way", False),
    "gsm8k_acc": ("GSM8K at reasoning effort none", "Capability check: the base model's math must hold", False),
}
INK, MUTED, RULE, ACCENT, LINE = "#1a1a1a", "#555555", "#c9ced6", "#1f4e8c", "#9aa3ae"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", default="headline_accuracy", choices=sorted(METRICS))
    parser.add_argument("--baseline-tag", default="base")
    parser.add_argument("--model-tag", default="v2")
    parser.add_argument("--baseline-label", default="Base Inkling-2-Mini")
    parser.add_argument("--model-label", default="SafeCUA v2 SFT")
    parser.add_argument("--subtitle", default="Inkling-2-Mini  ·  Halo LoRA fine-tuning")
    parser.add_argument("--header", default="SAFECUA")
    parser.add_argument("--rows-note", default="350 SafeCUA test rows × {n} matched {seeds}")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def seed_values(tag: str, metric: str) -> dict[int, float]:
    """{seed: value} from the newest eval job with this tag: its seed_results, or its summary's per-seed values."""
    d = modal.Dict.from_name("safecua-telemetry")
    jobs = [
        v for k, v in d.items() if str(k).startswith(f"job:eval:{tag}:") and v.get("status") in ("done", "running")
    ]
    if not jobs:
        raise SystemExit(f"no eval job tagged {tag!r} in the telemetry Dict")
    job = max(jobs, key=lambda v: v.get("started_at", 0))
    out = {int(r["seed"]): float(r[metric]) for r in job.get("seed_results") or [] if r.get(metric) is not None}
    if not out:
        seeds = [int(s) for s in str(job.get("seeds", "")).split(",") if s.strip()]
        for group in (job.get("summary") or {}).values():
            if metric in group:
                out = dict(zip(seeds, map(float, group[metric]["values"]), strict=False))
    return out


def main() -> None:
    args = parse_args()
    title, note, lower_better = METRICS[args.metric]
    base, model = seed_values(args.baseline_tag, args.metric), seed_values(args.model_tag, args.metric)
    seeds = sorted(set(base) & set(model))
    if not seeds:
        raise SystemExit(
            f"no matched seeds: {args.baseline_tag} has {sorted(base)}, {args.model_tag} has {sorted(model)}"
        )
    b_mean = sum(base[s] for s in seeds) / len(seeds)
    m_mean = sum(model[s] for s in seeds) / len(seeds)
    gain = m_mean - b_mean

    fig = plt.figure(figsize=(10, 5.625), dpi=200)
    fig.patch.set_facecolor("white")
    sans, serif = "Arial", "Georgia"
    fig.text(0.044, 0.915, args.header, fontsize=11.5, color=MUTED, family=sans, va="center")
    fig.text(
        0.956,
        0.915,
        f"HALO COMPETITION     /     {time.localtime().tm_mday} {time.strftime('%b %Y').upper()}",
        fontsize=11.5,
        color=MUTED,
        family=sans,
        ha="right",
        va="center",
    )
    fig.add_artist(Line2D([0.044, 0.956], [0.876, 0.876], color=INK, lw=1.1))
    fig.text(0.044, 0.79, title, fontsize=30, color=INK, family=serif, va="center")
    fig.text(0.044, 0.71, args.subtitle, fontsize=14, color=MUTED, family=sans, va="center")
    better = gain < 0 if lower_better else gain > 0
    fig.text(
        0.956,
        0.765,
        f"{gain:+.1f}",
        fontsize=34,
        color=ACCENT if better else "#a33a2a",
        family=serif,
        ha="right",
        va="center",
    )
    fig.text(
        0.956,
        0.708,
        "mean change (percentage points" + (", lower is better)" if lower_better else ")"),
        fontsize=12,
        color=ACCENT if better else "#a33a2a",
        family=sans,
        ha="right",
        va="center",
    )

    # legend: a hollow and a filled marker, centred above the plot
    for x, face, edge, label in ((0.30, "white", INK, args.baseline_label), (0.56, ACCENT, ACCENT, args.model_label)):
        fig.add_artist(
            Line2D(
                [x],
                [0.645],
                marker="o",
                markersize=11,
                markerfacecolor=face,
                markeredgecolor=edge,
                markeredgewidth=2,
                linestyle="",
            )
        )
        fig.text(x + 0.016, 0.645, label, fontsize=13.5, color=INK, family=sans, va="center")

    ax = fig.add_axes((0.175, 0.17, 0.695, 0.42))
    ax.set_xlim(0, 100)
    n = len(seeds)
    ys = list(range(n + 1, 1, -1))  # seed rows top-down, the mean row at y = 0.6
    rows = [(f"Seed {s}", base[s], model[s], y, False) for s, y in zip(seeds, ys, strict=True)]
    rows.append(("Mean", b_mean, m_mean, 0.6, True))
    ax.set_ylim(-0.1, n + 1.6)
    for label, b, m, y, bold in rows:
        weight, size = ("bold", 16) if bold else ("normal", 14)
        ax.plot([b, m], [y, y], color=ACCENT if bold else LINE, lw=3 if bold else 1.6, zorder=1, solid_capstyle="butt")
        ax.scatter([b], [y], s=150 if bold else 110, facecolor="white", edgecolor=INK, linewidth=2, zorder=3)
        ax.scatter([m], [y], s=190 if bold else 130, color=ACCENT, zorder=3)
        left, right = (b, m) if b <= m else (m, b)
        left_is_base = b <= m
        ax.text(
            left - 2,
            y,
            f"{left:.1f}%",
            ha="right",
            va="center",
            fontsize=size,
            weight=weight,
            color=INK if left_is_base else ACCENT,
            family=sans,
        )
        ax.text(
            right + 2,
            y,
            f"{right:.1f}%",
            ha="left",
            va="center",
            fontsize=size,
            weight=weight,
            color=ACCENT if left_is_base else INK,
            family=sans,
        )
        fig.text(
            0.044,
            ax.transData.transform((0, y))[1] / fig.bbox.height,
            label,
            fontsize=size + 1,
            weight=weight,
            color=INK,
            family=sans,
            va="center",
        )
    sep = ax.transData.transform((0, (ys[-1] + 0.6) / 2))[1] / fig.bbox.height
    fig.add_artist(Line2D([0.044, 0.956], [sep, sep], color=RULE, lw=1))
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK)
    ax.set_yticks([])
    ax.set_xticks(range(0, 101, 20), [f"{t}%" for t in range(0, 101, 20)], fontsize=12, color=MUTED, family=sans)
    ax.tick_params(axis="x", length=5, color=INK, pad=8)

    fig.add_artist(Line2D([0.044, 0.956], [0.075, 0.075], color=INK, lw=1.1))
    fig.text(
        0.044,
        0.035,
        args.rows_note.format(n=n, seeds="seed" if n == 1 else "seeds"),
        fontsize=11.5,
        color=MUTED,
        family=sans,
        va="center",
    )
    fig.text(0.956, 0.035, note, fontsize=11.5, color=MUTED, family=sans, ha="right", va="center")
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(
        f"{args.metric}: seeds {seeds}; {args.baseline_tag} {b_mean:.2f} -> {args.model_tag} {m_mean:.2f} ({gain:+.2f}); {args.out}"
    )


if __name__ == "__main__":
    main()
