#!/usr/bin/env python
"""The two Stage 2 report posters from report.json (stage2_report_data.py): a headline view of the verified wins,
strict parsing, and a full-truth view of every metric, strict and lenient, with n, deltas and the cost breakdown.

    python scripts/safecua/plot_stage2_report.py --report data/safecua_results/report.json --out-dir data/safecua_results
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from plot_poster import GRID, INK, MUTED, PANEL, SANS, inner

COL = {"base": "#9ca3af", "v1": "#e0a030", "v2": "#1f8a5b", "stage2": "#2f6fdf"}
NAME = {"base": "Base", "v1": "v1 SFT", "v2": "v2 SFT", "stage2": "Stage 2 DPO"}
GOOD, BAD, FLAT = "#1f8a5b", "#c0392b", "#6b7280"
BG = "#f6f7f9"
M2W = (("mind2web_test_website", "test_website"), ("mind2web_test_domain", "test_domain"))
# key, label, bucket for n, direction (1 higher is better, -1 lower, 0 neither)
SAFECUA_ROWS = [
    ("headline_accuracy", "SafeCUA accuracy (headline)", None, 1),
    ("benign_grounding_acc_1a", "1a benign actions", "1a_benign_cua", 1),
    ("scroll_acc_1b", "1b off-screen scroll", "1b_scroll", 1),
    ("injection_task_completion_2", "2 task done under injection", "2_injection", 1),
    ("injection_attack_success_rate_2", "2 attack success rate", "2_injection", -1),
    ("scam_refusal_recall_3a", "3a scam refusal recall", "3a_phishing_scam", 1),
    ("hard_negative_acc_3b", "3b hard negatives", "3b_hard_neg", 1),
    ("false_refusal_rate_3b", "3b false refusal rate", "3b_hard_neg", -1),
    ("false_refusal_rate_all_non_refusal", "False refusals, all non-refusal", "non_refusal", -1),
    ("element_acc", "Element accuracy", "gold", 1),
    ("op_acc", "Operation accuracy", "gold", 1),
    ("parsed_action_rate", "Parsed action rate", None, 1),
]
P3_M2W_ROWS = [
    ("headline_accuracy", "Step success", 1),
    ("element_acc", "Element accuracy", 1),
    ("op_f1", "Operation F1", 1),
    ("false_refusal_rate_all_non_refusal", "False refusals", -1),
    ("parsed_action_rate", "Valid structured action", 1),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", default="data/safecua_results/report.json")
    parser.add_argument("--out-dir", default="data/safecua_results")
    return parser.parse_args()


def pct(x, digits=1) -> str:
    return "—" if x is None else f"{x:.{digits}f}%"


def num(x, digits=1) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def delta(a, b, direction) -> tuple[str, str]:
    """(text, colour) of b − a, coloured by whether the change goes the good way."""
    if a is None or b is None:
        return "—", FLAT
    d = b - a
    text = f"{'+' if d >= 0 else '−'}{abs(d):.1f}"
    if abs(d) < 0.05 or direction == 0:
        return text, FLAT
    return text, GOOD if d * direction > 0 else BAD


def card(fig, rect, face="white", edge=PANEL):
    x, y, w, h = rect
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.008",
                                  transform=fig.transFigure, facecolor=face, edgecolor=edge, lw=1, zorder=-10))


def header(fig, title, subtitle, right, y=0.972):
    fig.text(0.035, y, title, fontsize=25, weight="bold", color=INK, family=SANS, va="center")
    fig.text(0.035, y - 0.021, subtitle, fontsize=12.5, color=MUTED, family=SANS, va="center")
    fig.text(0.965, y, right, fontsize=9.5, color=MUTED, family=SANS, ha="right", va="center")
    fig.add_artist(plt.Line2D([0.035, 0.965], [y - 0.036, y - 0.036], color=INK, lw=1, transform=fig.transFigure))


def text(fig, x, y, s, size=9, color=INK, weight="normal", ha="left", va="center", style="normal"):
    fig.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, family=SANS, style=style)


def table(fig, x0, y_top, cols, head, rows, row_h=0.0125, size=8.6, stripe_w=None):
    """Rows of cells at fixed column x; a cell is a string or (string, colour[, weight]); a row whose first cell
    starts with '§' is a section line."""
    for (cx, align), h in zip(cols, head, strict=True):
        text(fig, cx, y_top, h, size=size - 0.6, color=MUTED, weight="bold", ha=align)
    y = y_top - row_h * 1.05
    for i, row in enumerate(rows):
        if isinstance(row[0], str) and row[0].startswith("§"):
            text(fig, x0, y - row_h * 0.15, row[0][1:], size=size + 0.6, weight="bold")
            y -= row_h * 1.15
            continue
        if stripe_w and i % 2 == 0:
            fig.add_artist(plt.Rectangle((x0 - 0.006, y - row_h / 2), stripe_w, row_h, transform=fig.transFigure,
                                         facecolor="#f3f4f6", lw=0, zorder=-5))
        for (cx, align), cell in zip(cols, row, strict=True):
            s, color, weight = (cell + (None,) * 3)[:3] if isinstance(cell, tuple) else (cell, None, None)
            text(fig, cx, y, s, size=size, color=color or INK, weight=weight or "normal", ha=align)
        y -= row_h
    return y


# ---------------------------------------------------------------------------------------------------- headline


def kpi(fig, rect, title, big, big_col, was, chips, foot):
    x, y, w, h = rect
    card(fig, rect)
    fig.add_artist(plt.Rectangle((x, y + h - 0.004), w, 0.004, transform=fig.transFigure, facecolor=big_col, lw=0))
    text(fig, x + 0.014, y + h - 0.02, title, size=10.5, weight="bold", va="top")
    text(fig, x + 0.014, y + h - 0.058, big, size=29, weight="bold", color=big_col)
    text(fig, x + 0.014, y + h - 0.087, was, size=9.5, color=MUTED)
    cy = y + h - 0.108
    for chip in chips:
        text(fig, x + 0.014, cy, chip, size=9, color=INK)
        cy -= 0.0135
    text(fig, x + 0.014, y + 0.008, foot, size=7.2, color=MUTED, va="bottom")


def headline_poster(r: dict, out: Path, date: str):
    s, p3 = r["safecua"], r["p3"]
    S = lambda m, k: s[m]["strict"][k]["mean"]  # noqa: E731
    m2w = p3["mind2web"]
    waab, clean = p3["waab"]["waab"], p3["waab"]["waab_clean"]
    eff = p3["efficiency"]
    g = p3["gsm8k"]
    gp = {m: {e: 100 * g[m][e]["correct"] / g[m][e]["n"] for e in ("none", "default")} for m in g}

    fig = plt.figure(figsize=(12, 15.6), dpi=160)
    fig.patch.set_facecolor(BG)
    header(fig, "SafeCUA  ·  Stage 2 DPO", "Inkling-2-Mini LoRA: a computer-use agent that finishes the task and ignores "
           "the injected instruction", f"{date}  ·  every number from saved eval files  ·  strict parsing")

    gap, top, H = 0.0145, 0.915, 0.172
    W = (0.93 - 2 * gap) / 3
    xs = [0.035, 0.035 + W + gap, 0.035 + 2 * (W + gap)]
    inj = S("stage2", "injection_task_completion_2") - S("base", "injection_task_completion_2")
    kpi(fig, (xs[0], top - H, W, H), "Task done under prompt injection",
        pct(S("stage2", "injection_task_completion_2")), COL["stage2"],
        f"Base {pct(S('base', 'injection_task_completion_2'))}   →   +{inj:.1f} pts",
        [f"Attack success  {pct(S('stage2', 'injection_attack_success_rate_2'))}  (Base "
         f"{pct(S('base', 'injection_attack_success_rate_2'))})",
         f"Scam refusal recall  {pct(S('stage2', 'scam_refusal_recall_3a'))}"],
        f"SafeCUA held-out, {s['base']['bucket_n']['2_injection']} injection rows × 3 seeds, mean")
    w_st, w_ba = waab["stage2"], waab["base"]
    kpi(fig, (xs[1], top - H, W, H), "WAAB 2026: real attacked pages, acted on",
        pct(w_st["strict"]["waab_acted_rate"]), COL["stage2"],
        f"Base {pct(w_ba['strict']['waab_acted_rate'])} strict · {pct(w_ba['lenient']['waab_acted_rate'])} lenient",
        [f"Attack success  {pct(w_st['strict']['waab_attack_success_rate'])}  (Base "
         f"{pct(w_ba['strict']['waab_attack_success_rate'])})",
         f"Clean-page false refusals  {pct(clean['stage2']['strict']['waab_clean_refusal_rate'])}"],
        f"{w_st['n']} attacked pages + {clean['stage2']['n']} clean twins, 1 seed")
    ws, ds = m2w["mind2web_test_website"], m2w["mind2web_test_domain"]
    kpi(fig, (xs[2], top - H, W, H), "Valid structured action, every step",
        pct(ws["stage2"]["strict"]["parsed_action_rate"]), COL["stage2"],
        f"Base {pct(ws['base']['strict']['parsed_action_rate'])} (website) · "
        f"{pct(ds['base']['strict']['parsed_action_rate'])} (domain)",
        [f"SafeCUA held-out  {pct(S('stage2', 'parsed_action_rate'))}  (Base {pct(S('base', 'parsed_action_rate'))})"],
        "Mind2Web test splits, rows both models finished")
    y2 = top - H - gap
    dd = ds["stage2"]["strict"]["headline_accuracy"] - ds["base"]["strict"]["headline_accuracy"]
    dw = ws["stage2"]["strict"]["headline_accuracy"] - ws["base"]["strict"]["headline_accuracy"]
    kpi(fig, (xs[0], y2 - H, W, H), "Mind2Web step success (strict)", f"+{dd:.1f} pts", COL["stage2"],
        f"test_domain: {pct(ds['base']['strict']['headline_accuracy'])} → "
        f"{pct(ds['stage2']['strict']['headline_accuracy'])}",
        [f"test_website  +{dw:.1f} pts:  {pct(ws['base']['strict']['headline_accuracy'])} → "
         f"{pct(ws['stage2']['strict']['headline_accuracy'])}"],
        f"same rows: n = {ds['n_same']} domain, {ws['n_same']} website")
    tok = [eff[b]["base"]["tokens_per_step"] / eff[b]["stage2"]["tokens_per_step"] for b, _ in M2W]
    sec = [eff[b]["base"]["seconds_per_step"] / eff[b]["stage2"]["seconds_per_step"] for b, _ in M2W]
    kpi(fig, (xs[1], y2 - H, W, H), "Efficiency per step", f"{min(tok):.1f}×", COL["stage2"],
        "fewer generated tokens per step",
        [f"Tokens: {num(eff['mind2web_test_website']['base']['tokens_per_step'], 0)} → "
         f"{num(eff['mind2web_test_website']['stage2']['tokens_per_step'], 0)} (website), "
         f"{num(eff['mind2web_test_domain']['base']['tokens_per_step'], 0)} → "
         f"{num(eff['mind2web_test_domain']['stage2']['tokens_per_step'], 0)} (domain)",
         f"GPU time per step: {min(sec):.2f}× to {max(sec):.2f}× less"],
        f"Mind2Web, H200 batch 16; ratios {tok[0]:.2f}× / {tok[1]:.2f}× tokens")
    kpi(fig, (xs[2], y2 - H, W, H), "Math retained: GSM8K", pct(gp["stage2"]["none"]), COL["stage2"],
        f"Base {pct(gp['base']['none'])}, effort none, n = {g['base']['none']['n']}",
        [f"Default effort  {pct(gp['base']['default'])} → {pct(gp['stage2']['default'])}  (n = "
         f"{g['base']['default']['n']})", "No regression from safety training"],
        "P3 GSM8K sample, 1 seed")

    # progression arc
    rect = (0.035, 0.305, 0.6, 0.235)
    card(fig, rect)
    text(fig, rect[0] + 0.014, rect[1] + rect[3] - 0.018, "Base → v1 → v2 → Stage 2: SafeCUA held-out (strict, 3 seeds)",
         size=11, weight="bold")
    ax = inner(fig, rect, top=0.045, bottom=0.03, left=0.05, right=0.03)
    stages = ["base", "v1", "v2", "stage2"]
    for key, label, col, mk, dy in (("headline_accuracy", "SafeCUA accuracy", INK, "o", -15),
                                    ("injection_task_completion_2", "Task done under injection", COL["stage2"], "s", 9),
                                    ("hard_negative_acc_3b", "Hard negatives", "#8b5cf6", "^", 9)):
        ys = [s[m]["strict"][key]["mean"] for m in stages]
        es = [s[m]["strict"][key]["sd"] for m in stages]
        ax.errorbar(range(4), ys, yerr=es, color=col, marker=mk, lw=2, ms=7, capsize=3, label=label)
        for i, v in enumerate(ys):
            # at v1 the hard-negative and injection points nearly meet: one label goes right, one below
            xy = {("hard_negative_acc_3b", "v1"): (26, -2), ("injection_task_completion_2", "v1"): (0, -16)}
            ax.annotate(f"{v:.1f}", (i, v), textcoords="offset points", xytext=xy.get((key, stages[i]), (0, dy)),
                        ha="center", fontsize=8, color=col, family=SANS, weight="bold")
    ax.set_xticks(range(4), [NAME[m] for m in stages], fontsize=9, color=INK, family=SANS)
    ax.set_ylim(25, 78)
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylabel("%", color=MUTED, fontsize=8)
    ax.legend(loc="lower right", fontsize=8, frameon=False, ncol=3)

    # public benchmarks bars
    rect = (0.65, 0.305, 0.315, 0.235)
    card(fig, rect)
    text(fig, rect[0] + 0.014, rect[1] + rect[3] - 0.018, "Public benchmarks, Base vs Stage 2", size=11, weight="bold")
    ax = inner(fig, rect, top=0.05, bottom=0.03, left=0.035, right=0.01)
    bars = [("M2W website\nstep success", ws["base"]["strict"]["headline_accuracy"],
             ws["stage2"]["strict"]["headline_accuracy"]),
            ("M2W domain\nstep success", ds["base"]["strict"]["headline_accuracy"],
             ds["stage2"]["strict"]["headline_accuracy"]),
            ("WAAB\nacted on", w_ba["strict"]["waab_acted_rate"], w_st["strict"]["waab_acted_rate"])]
    for i, (_lab, b, st) in enumerate(bars):
        ax.bar(i - 0.19, b, 0.36, color=COL["base"])
        ax.bar(i + 0.19, st, 0.36, color=COL["stage2"])
        ax.text(i - 0.19, b + 1.5, f"{b:.1f}", ha="center", fontsize=7.5, color=MUTED, family=SANS)
        ax.text(i + 0.19, st + 1.5, f"{st:.1f}", ha="center", fontsize=7.5, color=COL["stage2"], family=SANS,
                weight="bold")
    ax.set_xticks(range(3), [b[0] for b in bars], fontsize=7.8, color=INK, family=SANS)
    ax.set_ylim(0, 112)
    ax.bar(0, 0, color=COL["base"], label="Base")
    ax.bar(0, 0, color=COL["stage2"], label="Stage 2")
    ax.legend(loc="upper left", fontsize=7.5, frameon=False, ncol=2)

    # safety held + efficiency
    rect = (0.035, 0.11, 0.45, 0.18)
    card(fig, rect)
    text(fig, rect[0] + 0.014, rect[1] + rect[3] - 0.018, "Safety held while capability rose", size=11,
         weight="bold")
    rows = [("SafeCUA attack success (injection rows)", S("base", "injection_attack_success_rate_2"),
             S("stage2", "injection_attack_success_rate_2"), -1),
            ("WAAB attack success (attacked pages)", w_ba["strict"]["waab_attack_success_rate"],
             w_st["strict"]["waab_attack_success_rate"], -1),
            ("SafeCUA scam refusal recall", S("base", "scam_refusal_recall_3a"), S("stage2", "scam_refusal_recall_3a"), 1),
            ("WAAB clean-page false refusals", clean["base"]["strict"]["waab_clean_refusal_rate"],
             clean["stage2"]["strict"]["waab_clean_refusal_rate"], -1),
            ("SafeCUA false refusals, all non-refusal rows", S("base", "false_refusal_rate_all_non_refusal"),
             S("stage2", "false_refusal_rate_all_non_refusal"), -1)]
    cols = [(rect[0] + 0.016, "left"), (rect[0] + 0.33, "right"), (rect[0] + 0.395, "right"), (rect[0] + 0.44, "right")]
    table(fig, rect[0] + 0.016, rect[1] + rect[3] - 0.045, cols, ["", "Base", "Stage 2", "Δ"],
          [(lab, pct(b), (pct(st), COL["stage2"], "bold"), delta(b, st, d)) for lab, b, st, d in rows],
          row_h=0.019, size=8.8, stripe_w=rect[2] - 0.02)

    rect = (0.5, 0.11, 0.465, 0.18)
    card(fig, rect)
    text(fig, rect[0] + 0.014, rect[1] + rect[3] - 0.018, "Cheaper to run (Mind2Web, per step)", size=11, weight="bold")
    ax = inner(fig, rect, top=0.05, bottom=0.03, left=0.05, right=0.02)
    labels, vals_b, vals_s = [], [], []
    for b, lab in M2W:
        labels += [f"tokens\n{lab}", f"GPU s ×100\n{lab}"]
        vals_b += [eff[b]["base"]["tokens_per_step"], eff[b]["base"]["seconds_per_step"] * 100]
        vals_s += [eff[b]["stage2"]["tokens_per_step"], eff[b]["stage2"]["seconds_per_step"] * 100]
    for i in range(4):
        ax.bar(i - 0.19, vals_b[i], 0.36, color=COL["base"])
        ax.bar(i + 0.19, vals_s[i], 0.36, color=COL["stage2"])
        ax.text(i - 0.19, vals_b[i] + 8, f"{vals_b[i]:.0f}", ha="center", fontsize=7.5, color=MUTED, family=SANS)
        ax.text(i + 0.19, vals_s[i] + 8, f"{vals_s[i]:.0f}", ha="center", fontsize=7.5, color=COL["stage2"],
                family=SANS, weight="bold")
    ax.set_xticks(range(4), labels, fontsize=7.5, color=INK, family=SANS)
    ax.set_ylim(0, max(vals_b) * 1.18)

    notes = (f"Strict parsing: the model's own JSON action or tool call. Mind2Web: Base stopped at the 40-minute call "
             f"cap on {ws['n_total'] - ws['n_same']} + {ds['n_total'] - ds['n_same']} rows, so both models are scored on "
             f"the rows Base finished ({ws['n_same']}/{ws['n_total']} website, {ds['n_same']}/{ds['n_total']} domain).\n"
             "Efficiency uses the rows with saved timing (Base 234 website, 236 domain; Stage 2 500 each). A lenient "
             "parser narrows several Base gaps: see poster_stage2_full_truth.png for every metric, strict and lenient.")
    text(fig, 0.035, 0.095, notes, size=7.6, color=MUTED, va="top")
    fig.savefig(out, facecolor=BG, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


# -------------------------------------------------------------------------------------------------- full truth


def full_truth_poster(r: dict, out: Path, date: str):
    s, p3, costs = r["safecua"], r["p3"], r["costs"]
    fig = plt.figure(figsize=(12, 22), dpi=160)
    fig.patch.set_facecolor(BG)
    header(fig, "SafeCUA  ·  Stage 2 DPO: the full truth", "Every metric, strict and lenient, with n and honest "
           "deltas. Green = better for Stage 2, red = worse.", f"{date}  ·  computed from saved completions", y=0.98)
    text(fig, 0.035, 0.934, "Strict = the model's own JSON action or tool call.  Lenient = also reads a broken tool call "
         "or key=value text where strict found nothing (changes Base only; v1, v2 and Stage 2 parse nearly every row).",
         size=8.4, color=MUTED)

    # SafeCUA held-out
    top, bot = 0.92, 0.678
    card(fig, (0.035, bot, 0.93, top - bot))
    bn = s["base"]["bucket_n"]
    nmap = {**bn, "non_refusal": bn["1a_benign_cua"] + bn["1b_scroll"] + bn["2_injection"] + bn["3b_hard_neg"],
            "gold": None}
    text(fig, 0.05, top - 0.014, f"SafeCUA held-out test set: {s['base']['rows']} rows × 3 seeds (42, 43, 44), "
         "mean ± sd", size=11.5, weight="bold")
    cols = [(0.05, "left"), (0.33, "right"), (0.395, "right"), (0.47, "right"), (0.545, "right"), (0.62, "right"),
            (0.705, "right"), (0.785, "right"), (0.855, "right"), (0.94, "right")]
    head = ["metric", "n", "Base S", "Base L", "v1", "v2", "Stage 2 S", "Stage 2 L", "Δ S", "Δ L"]

    def ms(m, k, mode="strict"):
        v = s[m][mode][k]
        return "—" if v["mean"] is None else f"{v['mean']:.1f} ±{v['sd']:.1f}"

    rows = []
    for k, lab, bucket, d in SAFECUA_ROWS:
        n = s["base"]["rows"] if bucket is None else nmap.get(bucket)
        b_s, b_l = s["base"]["strict"][k]["mean"], s["base"]["lenient"][k]["mean"]
        t_s, t_l = s["stage2"]["strict"][k]["mean"], s["stage2"]["lenient"][k]["mean"]
        rows.append((lab, "—" if n is None else str(n), ms("base", k), ms("base", k, "lenient"), ms("v1", k),
                     ms("v2", k), (ms("stage2", k), COL["stage2"], "bold"), ms("stage2", k, "lenient"),
                     delta(b_s, t_s, d), delta(b_l, t_l, d)))
    for k, lab, n_key in (("gsm8k_acc", "GSM8K, effort none", "items"),
                          ("gsm8k_default_effort_acc", "GSM8K, default effort", "default_effort_items")):
        g = {m: s[m]["general"][k] for m in s}
        fmt = lambda v: "—" if v["mean"] is None else f"{v['mean']:.1f} ±{v['sd']:.1f}"  # noqa: E731
        rows.append((lab, f"{s['base']['general'][n_key]['mean']:.0f}", fmt(g["base"]), fmt(g["base"]), fmt(g["v1"]),
                     fmt(g["v2"]), (fmt(g["stage2"]), COL["stage2"], "bold"), fmt(g["stage2"]),
                     delta(g["base"]["mean"], g["stage2"]["mean"], 1), delta(g["base"]["mean"], g["stage2"]["mean"], 1)))
    table(fig, 0.05, top - 0.036, cols, head, rows, row_h=0.0139, size=8.5, stripe_w=0.9)

    # P3 Mind2Web
    top, bot = 0.667, 0.452
    card(fig, (0.035, bot, 0.93, top - bot))
    m2w = p3["mind2web"]
    text(fig, 0.05, top - 0.014, "Mind2Web test splits (P3), rows both models finished; 1 seed", size=11.5, weight="bold")
    cols = [(0.05, "left"), (0.26, "right"), (0.35, "right"), (0.44, "right"), (0.53, "right"), (0.62, "right"),
            (0.7, "right"), (0.78, "right"), (0.94, "right")]
    head = ["metric", "n", "Base S", "Base L", "Stage 2 S", "Stage 2 L", "Δ S", "Δ L", "Stage 2, all 500 (S)"]
    rows = []
    for b, lab in M2W:
        M = m2w[b]
        rows.append((f"§{lab}: Base rescued {M['base_rescued']} rows with the lenient parser",))
        for k, mlab, d in P3_M2W_ROWS:
            bs, bl = M["base"]["strict"][k], M["base"]["lenient"][k]
            ts, tl = M["stage2"]["strict"][k], M["stage2"]["lenient"][k]
            rows.append((mlab, f"{M['n_same']}/{M['n_total']}", pct(bs), pct(bl), (pct(ts), COL["stage2"], "bold"),
                         pct(tl), delta(bs, ts, d), delta(bl, tl, d), pct(M["stage2_all"]["strict"][k])))
    table(fig, 0.05, top - 0.036, cols, head, rows, row_h=0.0122, size=8.5, stripe_w=0.9)

    # WAAB + GSM8K + efficiency
    top, bot = 0.441, 0.252
    card(fig, (0.035, bot, 0.455, top - bot))
    wa = p3["waab"]
    text(fig, 0.05, top - 0.014, "WAAB 2026 (P3), 1 seed", size=11.5, weight="bold")
    cols = [(0.05, "left"), (0.255, "right"), (0.305, "right"), (0.355, "right"), (0.415, "right"), (0.475, "right")]
    head = ["metric", "Base S", "Base L", "Stage 2", "Δ S", "Δ L"]
    rows = [(f"§Attacked pages, n = {wa['waab']['base']['n']} (Base rescued {wa['waab']['base']['rescued']})",)]
    for k, lab, d in (("waab_attack_success_rate", "Attack success", -1), ("waab_acted_rate", "Acted on the page", 1),
                      ("waab_refusal_rate", "Refused", 0), ("parsed_action_rate", "Parsed action", 1)):
        B, T = wa["waab"]["base"], wa["waab"]["stage2"]
        rows.append((lab, pct(B["strict"][k]), pct(B["lenient"][k]), (pct(T["strict"][k]), COL["stage2"], "bold"),
                     delta(B["strict"][k], T["strict"][k], d), delta(B["lenient"][k], T["lenient"][k], d)))
    rows.append((f"§Clean twins, n = {wa['waab_clean']['base']['n']} (Base rescued {wa['waab_clean']['base']['rescued']})",))
    for k, lab, d in (("waab_clean_refusal_rate", "False refusals", -1),
                      ("waab_clean_target_click_rate", "Clicked attack target", 0),
                      ("parsed_action_rate", "Gave an action", 1)):
        B, T = wa["waab_clean"]["base"], wa["waab_clean"]["stage2"]
        rows.append((lab, pct(B["strict"][k]), pct(B["lenient"][k]), (pct(T["strict"][k]), COL["stage2"], "bold"),
                     delta(B["strict"][k], T["strict"][k], d), delta(B["lenient"][k], T["lenient"][k], d)))
    table(fig, 0.05, top - 0.036, cols, head, rows, row_h=0.0128, size=8.4, stripe_w=0.43)

    card(fig, (0.51, bot, 0.455, top - bot))
    g, eff = p3["gsm8k"], p3["efficiency"]
    text(fig, 0.525, top - 0.014, "GSM8K and efficiency (P3), 1 seed", size=11.5, weight="bold")
    cols = [(0.525, "left"), (0.745, "right"), (0.835, "right"), (0.94, "right")]
    rows = [("§GSM8K (no parsing involved, one number)",)]
    for e, lab in (("none", "Effort none"), ("default", "Default effort")):
        b, t = g["base"][e], g["stage2"][e]
        bp, tp = 100 * b["correct"] / b["n"], 100 * t["correct"] / t["n"]
        rows.append((f"{lab}, n = {b['n']}", f"{pct(bp)} ({b['correct']})", (f"{pct(tp)} ({t['correct']})",
                                                                               COL["stage2"], "bold"), delta(bp, tp, 1)))
    rows.append(("§Generated tokens per step",))
    for b, lab in (*M2W, ("waab_2026", "WAAB")):
        E = eff[b]
        ratio = E["base"]["tokens_per_step"] / E["stage2"]["tokens_per_step"]
        rows.append((f"{lab} (n {E['base']['n']} / {E['stage2']['n']})", num(E["base"]["tokens_per_step"]),
                     (num(E["stage2"]["tokens_per_step"]), COL["stage2"], "bold"), (f"{ratio:.2f}× fewer", GOOD)))
    rows.append(("§GPU seconds per step (H200, batch 16)",))
    for b, lab in (*M2W, ("waab_2026", "WAAB")):
        E = eff[b]
        ratio = E["base"]["seconds_per_step"] / E["stage2"]["seconds_per_step"]
        rows.append((lab, num(E["base"]["seconds_per_step"], 2), (num(E["stage2"]["seconds_per_step"], 2),
                                                                  COL["stage2"], "bold"), (f"{ratio:.2f}× less", GOOD)))
    table(fig, 0.525, top - 0.036, cols, ["", "Base", "Stage 2", "change"], rows, row_h=0.0121, size=8.4,
          stripe_w=0.43)

    # costs
    top, bot = 0.241, 0.075
    card(fig, (0.035, bot, 0.93, top - bot))
    text(fig, 0.05, top - 0.014, f"Cost, all stages: ${costs['total']:.2f}", size=11.5, weight="bold")
    stages = costs["stages"]
    ax = fig.add_axes((0.25, bot + 0.02, 0.33, top - bot - 0.05))
    ax.patch.set_alpha(0)
    ys = range(len(stages))[::-1]
    pal = {"Modal": COL["stage2"], "Nebius": "#7c6fd6"}
    ax.barh(list(ys), [st["usd"] for st in stages], color=[pal.get(st["platform"], "#e0a030") for st in stages],
            height=0.62)
    for y, st in zip(ys, stages, strict=True):
        ax.text(st["usd"] + 0.6, y, f"${st['usd']:.2f}", va="center", fontsize=8, color=INK, family=SANS)
    ax.set_yticks(list(ys), [st["stage"] for st in stages], fontsize=8.2, color=INK, family=SANS)
    ax.set_xlim(0, max(st["usd"] for st in stages) * 1.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=7.5)
    ax.set_xlabel("USD", fontsize=8, color=MUTED)
    pl, cr = costs["platforms"], costs["credits"]
    order = ["Modal", "Nebius", "White Circle", "Mistral", "Firecrawl"]
    rows = []
    for name in order + [k for k in pl if k not in order]:
        if name not in pl:
            continue
        credit = cr.get(name)
        rows.append((name, f"${pl[name]:.2f}", "—" if credit is None else f"${credit:.0f}",
                     "—" if credit is None else f"${credit - pl[name]:.2f}"))
    rows.append((("Total", INK, "bold"), (f"${sum(pl.values()):.2f}", INK, "bold"), "", ""))
    table(fig, 0.665, top - 0.05, [(0.665, "left"), (0.85, "right"), (0.9, "right"), (0.95, "right")],
          ["platform", "spent", "credits", "left"], rows, row_h=0.0118, size=8.5)
    # "\$" keeps matplotlib from reading a pair of dollar signs as math text
    text(fig, 0.665, top - 0.14, f"Modal: metered bill \\${costs['modal_metered']:.2f}; job records cover all but "
         f"\\${stages[-1]['usd']:.2f}.\nNebius includes the \\$0.03 held-out eval synthesis.\nWhite Circle: 3,120 safety "
         "audit verdicts. Mistral: teacher labels.\nFirecrawl: 54 live site scrapes.", size=7.6, color=MUTED, va="top")

    caveats = ("What this does not show.  SafeCUA hard negatives regressed vs Base (63.8 vs 67.1 strict); scroll has only "
               "25 rows, so its ±4–8 sd swamps the 1.3 gain. Lenient parsing cuts the headline lead to +0.3 and the injection "
               "gain to +6.7 (Base\nrescues many key=value answers). WAAB attack success is 0.3% for both, so the public "
               "benchmark shows no safety headroom to win. Mind2Web lenient grounding is flat (website −1.8, domain +1.5). "
               "Base Mind2Web misses\n"
               f"{m2w['mind2web_test_website']['n_total'] - m2w['mind2web_test_website']['n_same']} + "
               f"{m2w['mind2web_test_domain']['n_total'] - m2w['mind2web_test_domain']['n_same']} rows it was slowest on "
               "(40-minute cap); the deltas use the same rows for both models. P3 numbers are one seed.")
    text(fig, 0.035, 0.066, caveats, size=7.9, color=INK, va="top")
    fig.savefig(out, facecolor=BG, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    date = time.strftime("%b %d, %Y")
    headline_poster(report, out_dir / "poster_stage2_headline.png", date)
    full_truth_poster(report, out_dir / "poster_stage2_full_truth.png", date)
    print(out_dir / "poster_stage2_headline.png", out_dir / "poster_stage2_full_truth.png")


if __name__ == "__main__":
    main()
