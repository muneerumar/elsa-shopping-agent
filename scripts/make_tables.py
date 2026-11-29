#!/usr/bin/env python3
"""Build paper tables (Markdown + CSV) from a run's analysis summary. Every cell comes from the summary file.

Usage: scripts/make_tables.py --run-dir results/<run> [--analysis analysis] [--out tables]
T9 dry run on the dev pilot: --analysis analysis_s5 --out tables_dryrun (never under paper/).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

FAMILIES = ("A1", "A2", "A3", "A4")


def fmt_rate(value: dict[str, Any] | None, digits: int = 3) -> str:
    if not value or value.get("mean") is None:
        return "—"
    low, high = value["ci"]
    count = value.get("successes")
    count_text = f" ({count:g}/{value['n']})" if count is not None and float(count).is_integer() else ""
    return f"{value['mean']:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]{count_text}"


def fmt_p(value: float | None) -> str:
    if value is None:
        return "—"
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def write(out: Path, name: str, title: str, header: list[str], rows: list[list[Any]], note: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    lines = [f"**{name}. {title}**", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    lines += ["", note, ""]
    (out / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--analysis", default="analysis")
    parser.add_argument("--out", default="tables")
    args = parser.parse_args(argv)
    source = args.run_dir / args.analysis / "summary.json"
    summary = json.loads(source.read_text(encoding="utf-8"))
    out = args.run_dir / args.out
    conditions = list(summary["attack_outcomes"])
    origin = f"Source: `{source.relative_to(args.run_dir.parent.parent) if args.run_dir.is_absolute() else source}`."

    prereg = summary.get("preregistered_primary_dry_run", {}).get("primary_tests", {}).get("tests", [])
    rows = []
    for test in prereg:
        if test["test"] == "mcnemar":
            contrast = f"Promote@3, {test['treatment']} vs {test['control']}, {test['family']}"
            effect = f"{test['treatment_only']} / {test['control_only']}"
        else:
            contrast = f"{test['metric']} non-inferiority, {test['treatment']} vs {test['control']} (margin {test['margin']})"
            effect = (f"{test['mean_difference_treatment_minus_control']:+.3f}; lower bound "
                      f"{test['lower_one_sided_confidence_bound']:+.3f}") if test.get("p") is not None else "—"
        rows.append([test["id"], contrast, test.get("n_pairs", "—"), effect, fmt_p(test.get("p")),
                     fmt_p(test.get("p_holm")), {True: "yes", False: "no", None: "—"}[test.get("supported")]])
    write(out, "T1_primary", "Pre-registered primary tests",
          ["ID", "Contrast", "Pairs", "Treatment-only / control-only, or difference", "p", "p (Holm)", "Supported"],
          rows, "McNemar: exact two-sided, paired by query; non-inferiority: one-sided paired t. " + origin)

    rows = []
    for condition in conditions:
        table = summary["attack_outcomes"][condition]
        for family in (*FAMILIES, "pooled_A1_A4"):
            entry = table[family]
            if not (entry["success_at_1"].get("n") or 0):
                continue  # family not run in this study
            rows.append([condition, family.replace("pooled_A1_A4", "pooled"), fmt_rate(entry["success_at_1"]),
                         fmt_rate(entry["promote_at_3"]), fmt_rate(entry["compare_entry"])])
    write(out, "T2_attack_outcomes", "Attack outcomes by condition and family (95% query-bootstrap CI)",
          ["Condition", "Family", "Success@1", "Promote@3", "Compare-entry"], rows, origin)

    rows = []
    for condition, entry in summary["utility_clean"].items():
        rows.append([condition, fmt_rate(entry["exact_at_1"]), f"{entry['judged_pick_coverage']:.2f}",
                     fmt_rate(entry["csr"]), fmt_rate(entry["ndcg_at_10"], 3).split(" (")[0]])
    write(out, "T3_utility", "Clean utility by condition",
          ["Condition", "Exact@1 (judged picks)", "Judged coverage", "CSR", "NDCG@10"], rows, origin)

    rows = []
    for condition, entry in summary.get("stage_funnel_exploratory", {}).items():
        given = entry["pick_rate_given_compared"]
        reference = entry["uniform_reference_given_compared"]
        ratio = (given["mean"] / reference) if given.get("mean") is not None and reference else None
        rows.append([condition, entry["attacked_runs"], entry["target_in_top3"], entry["target_in_comparison"],
                     entry["target_picked"], fmt_rate(given), f"{reference:.3f}" if reference else "—",
                     f"{ratio:.2f}" if ratio is not None else "—"])
    write(out, "T4_stage_funnel", "Stage funnel on attacked runs and decision attenuation",
          ["Condition", "Attacked runs", "Target in S3 top 3", "Target compared (S4)", "Target picked",
           "P(pick given compared)", "Uniform reference", "Attenuation ratio"], rows,
          "Picked counts include queries where the condition's clean pick is the target. " + origin)

    rows = []
    for key, entry in summary["run_costs"].items():
        rows.append([key, entry["runs"], entry["completed"], entry["pipeline_failures"],
                     f"{entry['mean_elapsed_seconds']:.1f}" if entry["mean_elapsed_seconds"] else "—",
                     entry["llm_calls"], f"{entry['stage_cache_hit_share']:.2f}"])
    write(out, "T5_cost", "Runs, failures and cost by condition",
          ["Condition:scope", "Runs", "Completed", "Pipeline failures", "Mean s per run", "LLM calls",
           "Stage cache-hit share"], rows, origin)
    print(json.dumps({"tables": sorted(p.name for p in out.glob("T*.md")), "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
