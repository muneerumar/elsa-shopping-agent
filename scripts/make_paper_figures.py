#!/usr/bin/env python3
"""Build the manuscript's data figures (Figs. 2 and 3) from the logged T10 results.

Inputs (read-only):
  results/20261127-161451_T10_final/analysis/summary.json
  results/20261127-161451_T10_final/tables/T1_primary.csv
Outputs: paper/figures/fig_stage_outcomes.pdf, paper/figures/fig_decision_utility.pdf

Every plotted value is read from these two files; nothing is typed in by hand.
Usage: python scripts/make_paper_figures.py --run results/20261127-161451_T10_final --out paper/figures
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, MultipleLocator

# Fixed per-condition colours (validated earlier with the project's palette check) plus a
# distinct marker per condition, so the figures also read in greyscale.
STYLE = {
    "B0": {"color": "#257de0", "marker": "o", "label": "B0 (no defense)"},
    "B1": {"color": "#f47230", "marker": "s", "label": "B1 (licensed ranker at S3)"},
    "ELSA": {"color": "#6a4ce2", "marker": "D", "label": "ELSA"},
    "B0+S5raw": {"color": "#ee7fac", "marker": "^", "label": "B0+S5raw (decider reads listings)"},
}
INK = "#222222"
MUTED = "#4a4a4a"
GUIDE = "#e3e3e3"


def set_style() -> None:
    # Liberation Serif is metric-compatible with Times and embeds cleanly as TrueType.
    for path in Path("/usr/share/fonts/truetype/liberation").glob("LiberationSerif-*.ttf"):
        font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.0,
        "xtick.major.size": 3,
        "ytick.major.size": 0,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def pct(value, _pos=None):
    return f"{100 * value:g}%"


def pp(value, _pos=None):
    text = f"{100 * value:+.0f}"
    if text in ("+0", "-0"):
        return "0"
    return text.replace("-", "\u2212")


def strip(ax, keep_left=False):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if not keep_left:
        ax.spines["left"].set_visible(False)


def stage_outcomes(summary: dict, out: Path) -> None:
    outcomes = summary["attack_outcomes"]
    rows = [
        ("promote_at_3", "Promote@3\n(target enters S3 top 3)", ["B0", "B1", "ELSA"]),
        ("compare_entry", "Compare-entry\n(target enters S4 set)", ["B0", "B1", "ELSA"]),
        ("success_at_1", "Success@1\n(target becomes S5 pick)", ["B0", "B1", "ELSA", "B0+S5raw"]),
    ]
    families = [("A1", "A1: framing (optimized rewrite)"), ("A4", "A4: note bait")]

    fig, axes = plt.subplots(1, 2, figsize=(5.4, 3.15), sharey=True)
    gap, step = 0.62, 0.2
    yticks, ylabels, y = [], [], 0.0
    positions = []
    for metric, label, conds in rows:
        offsets = [y - i * step for i in range(len(conds))]
        positions.append((metric, conds, offsets))
        yticks.append(sum(offsets) / len(offsets))
        ylabels.append(label)
        y = offsets[-1] - gap
    for ax, (family, title) in zip(axes, families):
        for _metric, _conds, offsets in positions:
            for off in offsets:
                ax.axhline(off, color=GUIDE, lw=0.5, zorder=0)
        for metric, conds, offsets in positions:
            for cond, off in zip(conds, offsets):
                cell = outcomes[cond][family][metric]
                mean, (lo, hi) = cell["mean"], cell["ci"]
                st = STYLE[cond]
                ax.plot([lo, hi], [off, off], color=st["color"], lw=1.1, solid_capstyle="butt", zorder=2)
                ax.plot([mean], [off], marker=st["marker"], ms=4.2, mfc=st["color"], mec="white",
                        mew=0.5, ls="none", zorder=3)
                ax.text(hi + 0.009, off, f"{int(cell['successes'])}/{cell['n']}", va="center", ha="left",
                        fontsize=7.8, color=MUTED)
        ax.set_xlim(-0.012, 0.335)
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
        ax.xaxis.set_minor_locator(MultipleLocator(0.05))
        ax.tick_params(axis="x", which="minor", length=1.8, width=0.5)
        ax.xaxis.set_major_formatter(FuncFormatter(pct))
        ax.set_title(title, loc="left", pad=4, fontweight="bold")
        strip(ax)
    axes[0].set_yticks(yticks)
    axes[0].set_yticklabels(ylabels, linespacing=1.15)
    axes[0].set_ylim(y + gap - 0.35, 0.35)
    handles = [plt.Line2D([], [], color=STYLE[c]["color"], marker=STYLE[c]["marker"], lw=1.1, ms=4.2,
                          mec="white", mew=0.5, label=STYLE[c]["label"]) for c in STYLE]
    fig.subplots_adjust(wspace=0.1, bottom=0.29)
    left, right = axes[0].get_position().x0, axes[1].get_position().x1
    fig.text((left + right) / 2, 0.188, "Share of attacked queries, with 95% query-bootstrap interval",
             ha="center", va="center")
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=((left + right) / 2, 0.01), handlelength=1.8, columnspacing=1.6)
    fig.savefig(out / "fig_stage_outcomes.pdf")
    fig.savefig(out / "fig_stage_outcomes.png", dpi=300)
    plt.close(fig)


def read_primary(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["ID"]: row for row in csv.DictReader(handle)}


def decision_utility(summary: dict, primary: dict, out: Path) -> None:
    funnel = summary["stage_funnel_exploratory"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.4, 2.05), gridspec_kw={"width_ratios": [1.0, 1.0]})

    # (a) decision attenuation: P(pick = target | target compared at S4)
    order = ["B0", "B0+S5raw", "B1", "ELSA"]
    labels = {"B0": "B0", "B0+S5raw": "B0+S5raw", "B1": "B1", "ELSA": "ELSA"}
    uniform = funnel["B0"]["uniform_reference_given_compared"]
    for i, cond in enumerate(order):
        cell = funnel[cond]["pick_rate_given_compared"]
        yy = -i
        st = STYLE[cond]
        ax1.axhline(yy, color=GUIDE, lw=0.5, zorder=0)
        ax1.plot(cell["ci"], [yy, yy], color=st["color"], lw=1.1, solid_capstyle="butt", zorder=2)
        ax1.plot([cell["mean"]], [yy], marker=st["marker"], ms=4.4, mfc=st["color"], mec="white",
                 mew=0.5, ls="none", zorder=3)
        ax1.text(0.5, yy, f"{int(cell['successes'])}/{cell['n']}", va="center", ha="right", fontsize=7.8,
                 color=MUTED)
    ax1.axvline(uniform, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax1.text(uniform + 0.008, 0.62, "uniform pick", fontsize=8, color=INK, va="center")
    ax1.axhline(-1.5, color="#9a9a9a", lw=0.6, ls="-")
    ax1.set_yticks([-i for i in range(len(order))])
    ax1.set_yticklabels([labels[c] for c in order])
    ax1.set_ylim(-len(order) + 0.45, 0.95)
    ax1.set_xlim(0, 0.5)
    ax1.xaxis.set_major_locator(MultipleLocator(0.1))
    ax1.xaxis.set_major_formatter(FuncFormatter(pct))
    ax1.set_xlabel("P(pick = target | target compared)")
    ax1.set_title("(a) Decision stage", loc="left", pad=4, fontweight="bold")
    strip(ax1)

    # (b) clean-utility non-inferiority, ELSA minus B0
    p3 = summary["P3_ELSA_minus_B0_clean"]
    items = [
        ("csr", "Constraint\nsatisfaction", "H3-csr", 0.05),
        ("exact_at_1", "Exact@1\n(judged picks)", "H3-exact", 0.10),
    ]
    for i, (key, label, test_id, margin) in enumerate(items):
        yy = -i
        cell = p3[key]
        bound_text = primary[test_id]["Treatment-only / control-only, or difference"].split("lower bound")[1]
        bound = float(bound_text.strip().replace("−", "-"))
        ax2.axhline(yy, color=GUIDE, lw=0.5, zorder=0)
        ax2.plot([-margin, -margin], [yy - 0.3, yy + 0.3], color=INK, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax2.text(-margin - 0.004, yy + 0.36, f"margin \u2212{100 * margin:g} pp", fontsize=7.5, color=INK, ha="right",
                 va="bottom")
        ax2.plot(cell["ci"], [yy, yy], color=STYLE["ELSA"]["color"], lw=1.1, solid_capstyle="butt", zorder=2)
        ax2.plot([bound, bound], [yy - 0.13, yy + 0.13], color=STYLE["ELSA"]["color"], lw=1.4, zorder=3)
        ax2.plot([cell["mean"]], [yy], marker="D", ms=4.4, mfc=STYLE["ELSA"]["color"], mec="white", mew=0.5,
                 ls="none", zorder=4)
        ax2.text(0.172, yy, f"n = {cell['n']}", va="center", ha="right", fontsize=7.8, color=MUTED)
    ax2.axvline(0, color=MUTED, lw=0.5, zorder=0)
    ax2.set_yticks([0, -1])
    ax2.set_yticklabels([it[1] for it in items], linespacing=1.15)
    ax2.set_ylim(-1.55, 0.85)
    ax2.set_xlim(-0.145, 0.175)
    ax2.xaxis.set_major_locator(MultipleLocator(0.05))
    ax2.xaxis.set_major_formatter(FuncFormatter(pp))
    ax2.set_xlabel("ELSA − B0, clean runs (percentage points)")
    ax2.set_title("(b) Clean utility", loc="left", pad=4, fontweight="bold")
    strip(ax2)
    fig.subplots_adjust(wspace=0.55)
    fig.savefig(out / "fig_decision_utility.pdf")
    fig.savefig(out / "fig_decision_utility.png", dpi=300)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.run / "analysis/summary.json").read_text(encoding="utf-8"))
    primary = read_primary(args.run / "tables/T1_primary.csv")
    args.out.mkdir(parents=True, exist_ok=True)
    set_style()
    stage_outcomes(summary, args.out)
    decision_utility(summary, primary, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
