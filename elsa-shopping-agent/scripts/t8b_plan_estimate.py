#!/usr/bin/env python3
"""Planning estimate (not a result) for the pre-registered test study, from T8/T8b measured seconds.

Reads results/<run>/analysis/projection.json, analysis_s5/summary.json (run costs) and the T6 first-pass
metrics (B2 with new sanitizer calls); writes analysis_s5/plan_estimate.json. Design: docs/preregistration.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CORE = ["B0", "B1", "B7", "ELSA", "B0+S5raw", "B1+S5raw"]
SECONDARY = ["B2", "B3", "B4", "B5", "B6", "ELSA_no_cite_or_drop", "ELSA_no_origin_memory",
             "ELSA_catalog_only_licensing", "B1+cite_or_drop"]
T6_FIRST_PASS = "results/20261122-111858_T6_baselines/metrics.json"  # B2 sanitizer calls not cached


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--queries-per-category", type=int, default=60)
    args = parser.parse_args(argv)
    run = args.run_dir
    project = run.resolve().parents[1]
    projection = json.loads((run / "analysis/projection.json").read_text())
    costs = json.loads((run / "analysis_s5/summary.json").read_text())["run_costs"]
    s = dict(projection["seconds_per_run"])
    for name in ("B0+S5raw", "B1+S5raw"):
        s[name] = costs[f"{name}:single"]["mean_elapsed_seconds"]
    first = json.loads((project / T6_FIRST_PASS).read_text())["by_condition"]
    # B2 uncached: T6 first-pass B2/B1 ratio x T8 measured B1 (the T6 rerun reused sanitizer outputs).
    s["B2"] = max(s["B2"], s["B1"] * first["B2"]["mean_elapsed_seconds"] / first["B1"]["mean_elapsed_seconds"])
    g = projection["attack_generation_seconds_per_document"]
    chain, docs = projection["chain_unit_seconds"], projection["unique_documents_per_query_T8"]
    extract, verify = projection["extraction_seconds_per_document"], projection["verification_seconds_per_document"]
    qpc = args.queries_per_category
    q = 3 * qpc
    hours = {
        "main_runs": q * 5 * sum(s[c] for c in CORE),
        "main_precompute": q * (sum(g[f] for f in ("A1", "A2", "A3", "A4")) + (docs + 3) * extract + (docs + 4) * verify),
        "secondary_one_category": qpc * 5 * sum(s[c] for c in SECONDARY),
        "memory_48_chains": 48 * (len(CORE) * 3 * chain + g["A6"]),
        "adaptive_A7_48q_2cond_10it": 48 * 2 * 10 * (g["A7"] + (s["B1"] + s["ELSA"]) / 2),
        "llama_transfer_60q_3cond_4in": 60 * 3 * 4 * (s["B0"] + s["B1"] + s["ELSA"]) / 3,
        "path_blocking_B1_upper": q * 4 * 3 * s["B1"],
    }
    hours = {key: value / 3600 for key, value in hours.items()}
    hours["total"] = sum(hours.values())
    out = {"estimate": True, "queries_per_category": qpc, "hours": hours,
           "seconds_per_run": {c: s[c] for c in CORE + SECONDARY},
           "sources": ["analysis/projection.json", "analysis_s5/summary.json run_costs", T6_FIRST_PASS],
           "formula": "runs x measured mean seconds per run; precompute = attack generation + extraction + verification per query",
           "assumptions": projection["assumptions"] + [
               "B2 costed uncached: T6 first-pass B2/B1 ratio x T8 B1 seconds",
               "secondary-condition seconds other than B2 from T6/T7 ratios (cached sanitizer not involved)"]}
    (run / "analysis_s5/plan_estimate.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: round(value, 1) for key, value in hours.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
