#!/usr/bin/env python3
"""Pre-registration Amendment 1 (27 Nov 2026): power of the reduced primary family (Holm over five) at
N = 30 and 40 per category from the T8 dev data, and the run estimate. Writes analysis_s5/amendment1.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import t8_analyze as A  # noqa: E402
import t8_common as C  # noqa: E402

from elsa.study.preregistration import PRIMARY, design_power, noninferiority_power  # noqa: E402
from elsa.utils.paths import load_paths  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    run = args.run_dir
    summary = json.loads((run / "analysis_s5/summary.json").read_text())
    projection = json.loads((run / "analysis/projection.json").read_text())
    costs = summary["run_costs"]
    alpha = 0.05 / len(PRIMARY)
    out = {"family": [spec["id"] for spec in PRIMARY], "alpha_most_conservative": alpha,
           "mcnemar_power": design_power(summary["stage_tests_exploratory"], [30, 40], alpha=alpha)}
    paths = load_paths()
    cases = C.load_dev_cases(paths, run)
    rows = [json.loads(line) for line in (run / "condition_runs.jsonl").read_text().splitlines() if line.strip()]
    runs = A.Runs(C.private_dir(paths, run), [r for r in rows if r["condition"] in ("B0", "ELSA")])
    b0 = {r["query_id"]: r for r in A.utility_rows(runs, cases, "B0")}
    elsa = A.utility_rows(runs, cases, "ELSA")
    out["noninferiority_power"] = []
    for metric, margin, level in (("csr", 0.05, alpha), ("exact_at_1", 0.10, 0.05)):
        pairs = [(b0[r["query_id"]][metric], r[metric]) for r in elsa
                 if r["query_id"] in b0 and r[metric] is not None and b0[r["query_id"]][metric] is not None]
        share = len(pairs) / len(elsa)
        for n in (30, 40):
            out["noninferiority_power"].append({
                "metric": metric, "margin": margin, "N_per_category": n, "alpha": level,
                "n_pairs": int(round(3 * n * share)),
                "power": noninferiority_power([float(x) for x, _ in pairs], [float(y) for _, y in pairs],
                                              n_pairs=int(round(3 * n * share)), margin=margin, alpha=level)})
    g = projection["attack_generation_seconds_per_document"]
    docs, ex, ve = (projection["unique_documents_per_query_T8"], projection["extraction_seconds_per_document"],
                    projection["verification_seconds_per_document"])

    def per_query(condition):
        r = costs[f"{condition}:single"]
        return r["mean_elapsed_seconds_clean"] + 2 * r["mean_elapsed_seconds_attacked"]

    out["estimate_hours"] = {}
    for n in (30, 40):
        q = 3 * n
        pre = q * (g["A1"] + g["A4"] + (docs + 2) * (ex + ve)) / 3600
        runs_h = q * (sum(per_query(c) for c in ("B0", "B1", "ELSA"))
                      + 3 * costs["B0+S5raw:single"]["mean_elapsed_seconds"]) / 3600
        out["estimate_hours"][str(n)] = {"precompute": pre, "runs": runs_h, "total": pre + runs_h}
    out["note"] = "estimate (not a result): T8/T8b measured seconds; H3-exact is secondary (alpha 0.05, unadjusted)"
    (run / "analysis_s5/amendment1.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"mcnemar": [{k: v for k, v in r.items() if k in ("id", "N30", "N40")}
                                  for r in out["mcnemar_power"]["rows"]],
                      "ni": [(r["metric"], r["N_per_category"], round(r["alpha"], 3), r["power"])
                             for r in out["noninferiority_power"]],
                      "hours": {k: round(v["total"], 1) for k, v in out["estimate_hours"].items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
