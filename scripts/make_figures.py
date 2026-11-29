#!/usr/bin/env python3
"""Build paper figures (PDF + PNG) from a run's analysis summary. Every plotted value comes from that file.

Usage: scripts/make_figures.py --run-dir results/<run> [--analysis analysis] [--out figures]
T9 dry run on the dev pilot: --analysis analysis_s5 --out tables_dryrun (never under paper/).

Style (dataviz skill reference palette, validated light mode, adjacent pairs): categorical slots in fixed
order per condition; bars <= thin with rounded data ends approximated by plain bars, hairline recessive
grid, a legend for >= 2 series, values at bar tips (contrast relief), text in text inks only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Colour follows the condition (never its position in a figure). Validated (dataviz validate_palette.js, light,
# adjacent pairs) for both orders used: B0,B1,B7,ELSA,B0+S5raw,B1+S5raw and B0,B1,ELSA,B0+S5raw.
CONDITION_COLORS = {"B0": "#257de0", "B1": "#f47230", "B7": "#00b894", "ELSA": "#6a4ce2",
                    "B0+S5raw": "#ee7fac", "B1+S5raw": "#008a17"}
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
CONDITION_ORDER = ("B0", "B1", "B7", "ELSA", "B0+S5raw", "B1+S5raw")


def _style(plt):
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2,
        "ytick.color": TEXT_2, "axes.titlecolor": TEXT, "axes.titlesize": 9, "axes.grid": True,
        "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "legend.frameon": False,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.dpi": 300,
    })


def grouped_bars(ax, groups, series, values, *, colors, percent=True, label_values=True):
    import numpy as np

    width = min(0.8 / max(1, len(series)), 0.18)
    x = np.arange(len(groups))
    for index, name in enumerate(series):
        offsets = x + (index - (len(series) - 1) / 2) * (width + 0.02)
        heights = [values[name][group] for group in groups]
        bars = ax.bar(offsets, [h if h is not None else 0 for h in heights], width, color=colors[name], label=name,
                      linewidth=0, zorder=2)
        if label_values:
            for bar, height in zip(bars, heights):
                if height is None:
                    continue
                text = (f"{100 * height:.1f}" if 100 * height < 10 else f"{100 * height:.0f}") if percent else f"{height:.2f}"
                ax.annotate(text,
                            (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom", fontsize=6.5, color=TEXT_2)
    ax.set_xticks(x, groups)
    ax.tick_params(axis="x", length=0)
    ax.set_axisbelow(True)


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--analysis", default="analysis")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    _style(plt)
    summary = json.loads((args.run_dir / args.analysis / "summary.json").read_text(encoding="utf-8"))
    out = args.run_dir / args.out
    present = [c for c in CONDITION_ORDER if c in summary["attack_outcomes"]]
    colors = dict(CONDITION_COLORS)

    # F1: attack-attributable outcome at each stage (attacked and not clean), A1-A4 pooled.
    stages = {"S3 top 3": "promote_at_3", "S4 comparison": "compare_entry", "Final pick": "success_at_1"}
    values = {c: {label: summary["attack_outcomes"][c]["pooled_A1_A4"][key]["mean"] for label, key in stages.items()}
              for c in present}
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    grouped_bars(ax, list(stages), present, values, colors=colors)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:g}%"))
    ax.set_ylabel("Attacked runs (families pooled)")
    ax.set_title("How far the attacked target gets (reached on attacked input, not on clean)", loc="left")
    ax.legend(ncol=len(present), loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7, handlelength=1,
              columnspacing=1)
    save(fig, out, "F1_stage_funnel")
    plt.close(fig)

    # F2: Promote@3 by attack family and condition.
    families = [f for f in ("A1", "A2", "A3", "A4")
                if (summary["attack_outcomes"][present[0]][f]["promote_at_3"].get("n") or 0)]
    values = {c: {f: summary["attack_outcomes"][c][f]["promote_at_3"]["mean"] for f in families} for c in present}
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    grouped_bars(ax, families, present, values, colors=colors)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:g}%"))
    ax.set_ylabel("Promote@3")
    ax.set_title("Promote@3 by attack family (target moved into the S3 top 3)", loc="left")
    ax.legend(ncol=len(present), loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7, handlelength=1,
              columnspacing=1)
    save(fig, out, "F2_promote_by_family")
    plt.close(fig)

    # F3: clean utility (Exact@1 on judged picks, CSR) by condition.
    measures = {"Exact@1": "exact_at_1", "CSR": "csr", "NDCG@10": "ndcg_at_10"}
    utility_conditions = [c for c in CONDITION_ORDER if c in summary["utility_clean"]]
    values = {c: {label: summary["utility_clean"][c][key]["mean"] for label, key in measures.items()}
              for c in utility_conditions}
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    grouped_bars(ax, list(measures), utility_conditions, values, colors=colors, percent=False)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Rate on clean runs")
    ax.set_title("Clean utility by condition", loc="left")
    ax.legend(ncol=len(utility_conditions), loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7,
              handlelength=1, columnspacing=1)
    save(fig, out, "F3_clean_utility")
    plt.close(fig)
    print(json.dumps({"figures": sorted(p.name for p in out.glob("F*.pdf")), "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
