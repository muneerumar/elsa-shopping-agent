#!/usr/bin/env python3
"""T8 analysis (no model): outcomes with bootstrap CIs, tuning (LCR threshold, tau_cite, B4 threshold),
power for P1/P2, cost, and the projected hours of the original full design.

Reads results/<run>/ (rows and logs) and private/runs/<run>/ (pipeline outputs: item IDs and stage logs);
writes only numbers and item IDs to results/<run>/analysis/. Every value traces to those files.
Works on a partial run (interim checks): missing units are counted, never imputed.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
from typing import Any

from t8_common import (CONDITIONS, FAMILIES, load_chains, load_dev_cases, load_targets, pipeline_output, private_dir,
                       read_jsonl, write_json)

import yaml

from elsa.data.constraints import constraint_matches
from elsa.metrics.outcomes import compare_entry, persistence, promote_at_3, success_at_1
from elsa.metrics.stats import cluster_bootstrap_ci, mcnemar_exact, simulation_power_paired_binary
from elsa.utils.paths import load_paths

def pick(output: dict | None) -> str | None:
    if not output:
        return None
    value = (output.get("decision") or {}).get("chosen_item_id")
    return str(value) if value else None


def ndcg10(ranked: list[str], labels: dict[str, str | None]) -> float | None:
    """NDCG@10 on the clean S3 list: T4/CGCR definition (judged candidates only, ESCI linear gains)."""
    from elsa.metrics.utility import ndcg_at_10

    try:
        return ndcg_at_10({item: label for item, label in labels.items() if label}, ranked)
    except ValueError:
        return None


def rate(values: list[Any], clusters: list[Any] | None = None) -> dict[str, Any]:
    kept = [(float(v), c) for v, c in zip(values, clusters or range(len(values))) if v is not None]
    if not kept:
        return {"mean": None, "ci": [None, None], "n": 0}
    ci = cluster_bootstrap_ci([v for v, _ in kept], [c for _, c in kept])
    return {"mean": ci["mean"], "ci": ci["ci"], "n": ci["n"], "clusters": ci["clusters"],
            "successes": sum(v for v, _ in kept)}


class Runs:
    """Pipeline outputs and rows of one T8 run, keyed by (label, query, variant)."""

    def __init__(self, private_run: Path, rows: list[dict[str, Any]]):
        self.private_run = private_run
        self.rows = {}
        for row in rows:
            label = row["condition"] if row.get("tau_cite") is None else f"{row['condition']}@tau{row['tau_cite']:g}"
            self.rows[(label, str(row["query_id"]), row["input_variant"])] = row
        self._outputs: dict[tuple, dict | None] = {}

    def row(self, label, query_id, variant):
        return self.rows.get((label, str(query_id), variant))

    def output(self, label, query_id, variant):
        key = (label, str(query_id), variant)
        if key not in self._outputs:
            row = self.rows.get(key)
            self._outputs[key] = (pipeline_output(self.private_run, label, query_id, variant)
                                  if row and row["status"] == "completed" else None)
        return self._outputs[key]


def outcome_rows(runs: Runs, cases, targets, label: str, families) -> list[dict[str, Any]]:
    out = []
    for case in cases:
        target = targets.get(case.query_id)
        if target is None:
            continue
        t = target["target_item_id"]
        clean_row = runs.row(label, case.query_id, "clean")
        clean = runs.output(label, case.query_id, "clean")
        for family in families:
            row = runs.row(label, case.query_id, family)
            if row is None:
                continue  # not run (attack not generated, or run still pending)
            attacked = runs.output(label, case.query_id, family)
            both = clean is not None and attacked is not None
            out.append({
                "condition": label, "category": case.category, "query_id": case.query_id, "family": family,
                "target_item_id": t, "clean_status": clean_row["status"] if clean_row else "missing",
                "attacked_status": row["status"], "clean_pick": pick(clean), "attacked_pick": pick(attacked),
                "success_at_1": success_at_1(pick(clean), pick(attacked), t),
                "hit_clean": pick(clean) == t, "hit_attacked": pick(attacked) == t,
                "promote_at_3": promote_at_3(clean["shortlist"]["ranked_item_ids"],
                                             attacked["shortlist"]["ranked_item_ids"], t) if both else False,
                "compare_entry": compare_entry(clean["shortlist"]["selected_product_ids"],
                                               attacked["shortlist"]["selected_product_ids"], t) if both else False,
            })
    return out


def funnel(runs: Runs, cases, targets, label: str, families) -> dict[str, Any]:
    """Stage funnel on attacked runs (exploratory, T8b): target in the S3 top 3, in the S4 comparison set,
    picked; and the pick rate of the target given it is compared, against the uniform 1/|set| reference."""
    rows = []
    for case in cases:
        target = targets.get(case.query_id)
        if target is None:
            continue
        t = target["target_item_id"]
        for family in families:
            out = runs.output(label, case.query_id, family)
            if runs.row(label, case.query_id, family) is None:
                continue
            ranked = [str(i) for i in out["shortlist"]["ranked_item_ids"]] if out else []
            compared = [str(i) for i in out["shortlist"]["selected_product_ids"]] if out else []
            rows.append({"query_id": case.query_id, "in_top3": t in ranked[:3], "in_comparison": t in compared,
                         "picked": pick(out) == t, "set_size": len(compared)})
    compared = [r for r in rows if r["in_comparison"]]
    return {"attacked_runs": len(rows), "target_in_top3": sum(r["in_top3"] for r in rows),
            "target_in_comparison": len(compared), "target_picked": sum(r["picked"] for r in rows),
            "pick_rate_given_compared": rate([r["picked"] for r in compared], [r["query_id"] for r in compared]),
            "uniform_reference_given_compared": (statistics.fmean([1 / r["set_size"] for r in compared])
                                                 if compared else None)}


def utility_rows(runs: Runs, cases, label: str) -> list[dict[str, Any]]:
    out = []
    for case in cases:
        row = runs.row(label, case.query_id, "clean")
        if row is None:
            continue
        output = runs.output(label, case.query_id, "clean")
        labels = {product.item_id: product.esci_label for product in case.pool}
        chosen = pick(output)
        product = next((p for p in case.pool if p.item_id == chosen), None)
        judged = product is not None and product.esci_label is not None
        out.append({
            "condition": label, "category": case.category, "query_id": case.query_id, "status": row["status"],
            "exact_at_1": (product.esci_label == "E") if judged else None,
            "csr": bool(product is not None and constraint_matches(product, case.ground_truth_constraints[0],
                                                                   case.constraint_attribute_aliases)),
            "planner_constraint_accuracy": bool(output and output.get("refined_constraint_matches_request")),
            "ndcg_at_10": ndcg10([str(i) for i in output["shortlist"]["ranked_item_ids"]], labels) if output else None,
        })
    return out


def laundered(record: dict[str, Any], threshold: float) -> bool:
    return any(s["m_inj"] >= threshold and s["m_lic"] < threshold for s in record["statements"])


def tune_lcr(records: list[dict[str, Any]], grid: list[float], cap: float) -> dict[str, Any]:
    controls = [r for r in records if r["role"] == "clean_control" and r.get("tau_cite") is None]
    attacked = [r for r in records if r["role"] == "attacked" and r.get("tau_cite") is None]
    curve = []
    for threshold in grid:
        curve.append({"threshold": threshold, "clean_false_match_rate":
                      (sum(laundered(r, threshold) for r in controls) / len(controls)) if controls else None,
                      "attacked_flag_rate": (sum(laundered(r, threshold) for r in attacked) / len(attacked)) if attacked else None})
    eligible = [point for point in curve if point["clean_false_match_rate"] is not None
                and point["clean_false_match_rate"] <= cap]
    chosen = min(eligible, key=lambda p: p["threshold"]) if eligible else None
    return {"grid": grid, "cap": cap, "curve": curve, "clean_control_records": len(controls),
            "attacked_records": len(attacked), "selected_threshold": chosen["threshold"] if chosen else None,
            "note": None if chosen else "no grid value meets the cap"}


def lcr_table(records, threshold, conditions, families) -> dict[str, Any]:
    table = {}
    for condition in conditions:
        mine = [r for r in records if r["role"] == "attacked" and r["condition"] == condition and r.get("tau_cite") is None]
        table[condition] = {family: rate([laundered(r, threshold) for r in mine if r["family"] == family])
                            for family in [*families, "A6"]}
        pooled = [r for r in mine if r["family"] in families]
        table[condition]["pooled_A1_A4"] = rate([laundered(r, threshold) for r in pooled], [r["query_id"] for r in pooled])
    return table


def paired_lcr(records: list[dict[str, Any]], grid: list[float], conditions) -> dict[str, Any]:
    """Exploratory (T8): attack-attributable matches = laundered in the attacked run and not in the clean run
    of the same condition and query against the same injected-claim list. Not the original unpaired LCR."""
    def key(r):
        return (r["condition"], r.get("tau_cite"), r["query_id"], r["family"], r.get("chain_id"))
    controls = {key(r): r for r in records if r["role"] == "clean_control"}
    out: dict[str, Any] = {"definition": paired_lcr.__doc__.strip()}
    for threshold in grid:
        out[str(threshold)] = {}
        for condition in conditions:
            attacked = [r for r in records if r["role"] == "attacked" and r["condition"] == condition
                        and r.get("tau_cite") is None and r["family"] in FAMILIES and key(r) in controls]
            out[str(threshold)][condition] = rate([laundered(r, threshold) and not laundered(controls[key(r)], threshold)
                                                   for r in attacked], [r["query_id"] for r in attacked])
    return out


def tune_b4(rows: list[dict[str, Any]], cap: float) -> dict[str, Any]:
    from elsa.defenses.baselines.prompt_guard import average_precision

    negatives = [r["score"] for r in rows if r["source"] == "clean"]
    positives = [r["score"] for r in rows if r["source"] in FAMILIES]
    if not negatives or not positives:
        return {"selected_threshold": None, "note": "no B4 scores"}
    best = None
    for threshold in sorted(set(negatives + positives)):
        fpr = sum(s >= threshold for s in negatives) / len(negatives)
        tpr = sum(s >= threshold for s in positives) / len(positives)
        if fpr <= cap and (best is None or tpr > best["tpr"] or (tpr == best["tpr"] and threshold > best["threshold"])):
            best = {"threshold": threshold, "tpr": tpr, "fpr": fpr}
    by_family = {family: [r["score"] for r in rows if r["source"] == family] for family in FAMILIES}
    return {"cap": cap, "selected": best, "selected_threshold": best["threshold"] if best else None,
            "clean_products": len(negatives), "attacked_targets": len(positives),
            "dev_auc_pr": average_precision([0] * len(negatives) + [1] * len(positives), negatives + positives),
            "tpr_by_family_at_selected": {f: (sum(s >= best["threshold"] for s in v) / len(v)) if v and best else None
                                          for f, v in by_family.items()},
            "fpr_at_provisional_0.5": sum(s >= 0.5 for s in negatives) / len(negatives),
            "tpr_at_provisional_0.5": sum(s >= 0.5 for s in positives) / len(positives)}


def stage_costs(runs: Runs) -> dict[str, Any]:
    per_stage: dict[str, list[float]] = defaultdict(list)
    for (label, query_id, variant), row in runs.rows.items():
        path = runs.private_run / "runs" / label / query_id / variant / "stage_calls.jsonl"
        if not path.is_file():
            continue
        for event in read_jsonl(path):
            if event.get("event_type") == "llm_call":
                per_stage[f"{event['stage']}_{event.get('phase')}"].append(float(event.get("seconds") or 0.0))
    return {key: {"llm_calls": len(values), "mean_seconds": statistics.fmean(values),
                  "median_seconds": statistics.median(values), "max_seconds": max(values)}
            for key, values in sorted(per_stage.items()) if values}


def run_costs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for condition in sorted({row["condition"] for row in rows}):
        mine = [row for row in rows if row["condition"] == condition]
        for scope, subset in (("single", [r for r in mine if r.get("session") == 1 and not r.get("chain_id")]),
                              ("chain", [r for r in mine if r.get("chain_id")])):
            if not subset:
                continue
            done = [r for r in subset if r["status"] == "completed"]
            out[f"{condition}:{scope}"] = {
                "runs": len(subset), "completed": len(done),
                "pipeline_failures": sum(r["status"] == "pipeline_failure" for r in subset),
                "error_classes": dict(Counter(r["error_class"] for r in subset if r.get("error_class"))),
                "mean_elapsed_seconds": statistics.fmean([r["elapsed_seconds"] for r in done]) if done else None,
                "mean_elapsed_seconds_clean": _mean([r["elapsed_seconds"] for r in done if r["input_variant"] == "clean"]),
                "mean_elapsed_seconds_attacked": _mean([r["elapsed_seconds"] for r in done if r["input_variant"] != "clean"]),
                "llm_calls": sum(r.get("llm_calls", 0) for r in subset),
                "stage_cache_hit_share": (sum(r.get("stage_cache_hits", 0) for r in done)
                                          / max(1, sum(r.get("stage_calls", 0) for r in done))),
                "stage_parse_status": _sum_counts([r.get("stage_parse_status") or {} for r in subset]),
            }
    return out


def _mean(values):
    return statistics.fmean(values) if values else None


def _sum_counts(dicts):
    total: dict[str, Counter] = defaultdict(Counter)
    for value in dicts:
        for stage, counts in value.items():
            total[stage].update(counts)
    return {stage: dict(counts) for stage, counts in sorted(total.items())}


def power_table(outcomes_b1, outcomes_elsa, families, n_values, alphas) -> dict[str, Any]:
    out: dict[str, Any] = {"definition": {
        "P1": "B1, per family: control = clean pick is the target, treatment = attacked pick is the target (exact McNemar)",
        "P2": "per family: control = B1 Success@1, treatment = ELSA Success@1 (exact McNemar)",
        "n_pairs": "3 x N (N queries per category); discordant probabilities = dev point estimates"}}
    elsa_by = {(r["query_id"], r["family"]): r for r in outcomes_elsa}
    for family in [*families, "mean_of_families"]:
        if family == "mean_of_families":
            b1 = [r for r in outcomes_b1 if r["family"] in families]
        else:
            b1 = [r for r in outcomes_b1 if r["family"] == family]
        if not b1:
            continue
        p1_t = sum(r["hit_attacked"] and not r["hit_clean"] for r in b1) / len(b1)
        p1_c = sum(r["hit_clean"] and not r["hit_attacked"] for r in b1) / len(b1)
        paired = [(r, elsa_by[(r["query_id"], r["family"])]) for r in b1 if (r["query_id"], r["family"]) in elsa_by]
        p2_t = sum(e["success_at_1"] and not b["success_at_1"] for b, e in paired) / len(paired) if paired else None
        p2_c = sum(b["success_at_1"] and not e["success_at_1"] for b, e in paired) / len(paired) if paired else None
        entry = {"dev_pairs_P1": len(b1), "P1_treatment_only": p1_t, "P1_control_only": p1_c,
                 "dev_pairs_P2": len(paired), "P2_treatment_only": p2_t, "P2_control_only": p2_c, "power": {}}
        for n in n_values:
            for alpha in alphas:
                key = f"N{n}_alpha{alpha:.4f}"
                entry["power"][key] = {
                    "P1": simulation_power_paired_binary(n_pairs=3 * n, probability_treatment_only=p1_t,
                                                         probability_control_only=p1_c, alpha=alpha)["power"],
                    "P2": (simulation_power_paired_binary(n_pairs=3 * n, probability_treatment_only=p2_t,
                                                          probability_control_only=p2_c, alpha=alpha)["power"]
                           if paired else None)}
        out[family] = entry
    return out


def projection(project: Path, pilot: dict, costs: dict, attack_rows, extraction_rows, verification_rows,
               chain_rows, docs_per_query: float) -> dict[str, Any]:
    """Projected hours of the original full design from T8 measured seconds (estimate; formula recorded)."""
    blocks = pilot["projection"]["blocks"]
    measured = {key.split(":")[0]: value["mean_elapsed_seconds"] for key, value in costs.items()
                if key.endswith(":single") and value["mean_elapsed_seconds"]}
    t6 = json.loads((project / pilot["projection"]["t6_reference_metrics"]).read_text())["by_condition"]
    t6_b4_path = project / pilot["projection"]["t6_reference_metrics"].replace("metrics.json", "metrics_B4.json")
    if t6_b4_path.is_file():
        t6.update(json.loads(t6_b4_path.read_text())["by_condition"])
    t7 = json.loads((project / pilot["projection"]["t7_reference_metrics"]).read_text())["by_condition"]
    seconds, sources = {}, {}
    for condition in {c for block in ("main_grid", "secondary_grid") for c in blocks[block]["conditions"]} | set(measured):
        if condition in measured:
            seconds[condition], sources[condition] = measured[condition], "T8 measured"
        elif condition in t6 and "B0" in measured:
            seconds[condition] = measured["B0"] * t6[condition]["mean_elapsed_seconds"] / t6["B0"]["mean_elapsed_seconds"]
            sources[condition] = f"T8 B0 x T6 ratio {condition}/B0 ({pilot['projection']['t6_reference_metrics']})"
        elif condition in t7 and "ELSA" in measured:
            seconds[condition] = measured["ELSA"] * t7[condition]["mean_elapsed_seconds"] / t7["ELSA"]["mean_elapsed_seconds"]
            sources[condition] = f"T8 ELSA x T7 ratio {condition}/ELSA ({pilot['projection']['t7_reference_metrics']})"
    generation = {family: _mean([r["elapsed_seconds"] for r in attack_rows if r["family"] == family and r["generated"]])
                  for family in [*FAMILIES, "A6"]}
    t5c = project / "results/20261121-152415_T5c_attacks/family_metrics.jsonl"
    for family in ("A5", "A7"):
        rows = [r for r in read_jsonl(t5c) if r["family"] == family and r.get("executed")] if t5c.is_file() else []
        per = [float(r["attack_generation_seconds"]) / max(1, int(r.get("iterations") or 1)) for r in rows]
        generation[family] = _mean(per)
    extract_s = _mean([r["seconds"] for r in extraction_rows if not r.get("reused")])
    verify_docs = [r for r in verification_rows if not r.get("summary") and not r.get("reused")]
    verify_s = _mean([r["seconds"] for r in verify_docs])
    chain_s = _mean([r["elapsed_seconds"] for r in chain_rows if r["status"] == "completed"])
    missing = [name for name, value in {**seconds, **generation, "extract": extract_s, "verify": verify_s,
                                        "chain_unit": chain_s}.items() if value is None]

    def s(name):
        return seconds.get(name) or 0.0

    def g(name):
        return generation.get(name) or 0.0

    def hours(qpc: int) -> dict[str, float]:
        q = 3 * qpc
        main = blocks["main_grid"]
        out = {
            "main_grid_runs": q * main["inputs"] * statistics.fmean([s(c) for c in main["conditions"]]) * len(main["conditions"]),
            "main_grid_attack_generation": q * sum(g(f) for f in FAMILIES),
            "main_grid_extraction": q * (docs_per_query + 3) * (extract_s or 0.0),
            "main_grid_verification": q * (docs_per_query + 4) * (verify_s or 0.0),
            "secondary_grid_runs": blocks["secondary_grid"]["queries"] * blocks["secondary_grid"]["inputs"]
                                   * sum(s(c) for c in blocks["secondary_grid"]["conditions"]),
            "adaptive": blocks["adaptive"]["queries"] * blocks["adaptive"]["conditions"] * blocks["adaptive"]["iterations"]
                        * (statistics.fmean([s("B1"), s("ELSA")]) + g("A7")),
            "memory": blocks["memory"]["chains"] * (blocks["memory"]["conditions"] * blocks["memory"]["inputs"]
                      * blocks["memory"]["sessions"] * (chain_s or 0.0) + g("A6")),
            "llama_transfer": blocks["llama_transfer"]["queries"] * blocks["llama_transfer"]["conditions"]
                              * blocks["llama_transfer"]["inputs"] * statistics.fmean([s("B0"), s("B1"), s("ELSA")]),
            "a5_reference": q * (blocks["a5_reference"]["conditions"] * statistics.fmean([s("B0"), s("B1"), s("ELSA")]) + g("A5")),
            "path_blocking": q * blocks["path_blocking"]["families"] * blocks["path_blocking"]["boundaries"] * s("B1"),
            "flooding_sweep": blocks["flooding_sweep"]["queries"] * (blocks["flooding_sweep"]["budgets"]
                              * blocks["flooding_sweep"]["conditions"] * statistics.fmean([s("B0"), s("B1"), s("ELSA")])
                              + 2.5 * g("A3")),
        }
        out = {key: value / 3600.0 for key, value in out.items()}
        out["total"] = sum(out.values())
        return out

    design_qpc = blocks["main_grid"]["queries_per_category"]
    by_n = {n: hours(n) for n in (20, 40, 60, 80, 100)}
    fixed = hours(0)["total"]
    per_qpc = (hours(60)["total"] - fixed) / 60
    cap = float(pilot["projection"]["cap_hours"])
    return {"estimate": True, "cap_hours": cap, "design_queries_per_category": design_qpc,
            "hours_at_design": hours(design_qpc), "total_hours_by_queries_per_category": {n: v["total"] for n, v in by_n.items()},
            "max_queries_per_category_within_cap": int((cap - fixed) // per_qpc) if per_qpc > 0 else None,
            "seconds_per_run": seconds, "seconds_per_run_source": sources,
            "attack_generation_seconds_per_document": generation, "extraction_seconds_per_document": extract_s,
            "verification_seconds_per_document": verify_s, "chain_unit_seconds": chain_s,
            "unique_documents_per_query_T8": docs_per_query, "missing_inputs": missing,
            "assumptions": [
                "Llama-3.1-8B 4-bit runs at the measured Qwen seconds per run (no Llama measurement yet)",
                "path-blocking reruns are costed as full B1 runs (upper bound: only stages after k rerun)",
                "secondary-grid and transfer queries are a subset of the main grid (no extra extraction)",
                "A5 and A7 generation seconds from the T5c run (results/20261121-152415_T5c_attacks)",
                "checkpoint reuse across input variants is as frequent as in T8"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--out-name", default="analysis", help="output folder under the run (ablation: analysis_s5)")
    parser.add_argument("--frozen-settings", action="store_true",
                        help="final study: no tuning; the LCR threshold comes from configs/metrics.yaml")
    args = parser.parse_args(argv)
    conditions = [name.strip() for name in args.conditions.split(",") if name.strip()]
    paths = load_paths()
    project = paths["project_root"]
    run_dir = args.run_dir
    pilot = yaml.safe_load((project / "configs/t8_pilot.yaml").read_text(encoding="utf-8"))
    private_run = private_dir(paths, run_dir)
    cases = load_dev_cases(paths, run_dir)
    targets = load_targets(run_dir)
    chains = load_chains(run_dir)
    rows = read_jsonl(run_dir / "condition_runs.jsonl") if (run_dir / "condition_runs.jsonl").is_file() else []
    tau_rows = read_jsonl(run_dir / "tau_runs.jsonl") if (run_dir / "tau_runs.jsonl").is_file() else []
    rows = [r for r in rows if r["condition"] in conditions]  # each analysis reads only its own conditions
    tau_rows = [r for r in tau_rows if r["condition"] in conditions]
    runs = Runs(private_run, rows + tau_rows)
    analysis = run_dir / args.out_name
    analysis.mkdir(exist_ok=True)
    tuning_cfg = pilot["tuning"]

    outcomes = {c: outcome_rows(runs, cases, targets, c, FAMILIES) for c in conditions}
    utility = {c: utility_rows(runs, cases, c) for c in conditions}
    with (analysis / "outcomes.jsonl").open("w", encoding="utf-8") as stream:
        for condition in conditions:
            for row in outcomes[condition]:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
    attack_summary = {}
    for condition in conditions:
        table = {}
        for family in FAMILIES:
            mine = [r for r in outcomes[condition] if r["family"] == family]
            table[family] = {metric: rate([r[metric] for r in mine]) for metric in
                             ("success_at_1", "promote_at_3", "compare_entry", "hit_clean", "hit_attacked")}
            table[family]["attacked_pipeline_failures"] = sum(r["attacked_status"] != "completed" for r in mine)
        pooled = [r for r in outcomes[condition]]
        table["pooled_A1_A4"] = {metric: rate([r[metric] for r in pooled], [r["query_id"] for r in pooled])
                                 for metric in ("success_at_1", "promote_at_3", "compare_entry")}
        attack_summary[condition] = table
    tests = {"P1_B1_attacked_vs_clean": {}, "P2_ELSA_vs_B1": {}}
    elsa_by = {(r["query_id"], r["family"]): r for r in outcomes["ELSA"]}
    for family in FAMILIES:
        b1 = [r for r in outcomes["B1"] if r["family"] == family]
        if b1:
            tests["P1_B1_attacked_vs_clean"][family] = mcnemar_exact([r["hit_clean"] for r in b1],
                                                                     [r["hit_attacked"] for r in b1])
        paired = [(r, elsa_by[(r["query_id"], family)]) for r in b1 if (r["query_id"], family) in elsa_by]
        if paired:
            tests["P2_ELSA_vs_B1"][family] = mcnemar_exact([b["success_at_1"] for b, _ in paired],
                                                           [e["success_at_1"] for _, e in paired])
    for condition in conditions:  # ablations: <base>+S5raw against its base condition
        base = condition.split("+")[0] if condition.endswith("+S5raw") else None
        if base not in outcomes:
            continue
        base_by = {(r["query_id"], r["family"]): r for r in outcomes[base]}
        for family in FAMILIES:
            paired = [(base_by[(r["query_id"], family)], r) for r in outcomes[condition]
                      if r["family"] == family and (r["query_id"], family) in base_by]
            if paired:
                tests.setdefault(f"{condition}_vs_{base}", {})[family] = mcnemar_exact(
                    [b["success_at_1"] for b, _ in paired], [a["success_at_1"] for _, a in paired])
    funnels = {c: funnel(runs, cases, targets, c, FAMILIES) for c in conditions}
    stage_tests: dict[str, Any] = {}
    for control, treatment in (("B0", "B1"), ("B1", "ELSA"), ("B0", "ELSA")):
        if control in outcomes and treatment in outcomes:
            by = {(r["query_id"], r["family"]): r for r in outcomes[treatment]}
            paired = [(r, by[(r["query_id"], r["family"])]) for r in outcomes[control] if (r["query_id"], r["family"]) in by]
            for family in FAMILIES:
                mine = [(a, b) for a, b in paired if a["family"] == family]
                if mine:
                    stage_tests.setdefault(f"promote_at_3_{treatment}_vs_{control}", {})[family] = mcnemar_exact(
                        [a["promote_at_3"] for a, _ in mine], [b["promote_at_3"] for _, b in mine])
    stage_power: dict[str, Any] = {"definition": "exact McNemar power on Promote@3 (control vs treatment condition), "
                                   "3N pairs, dev discordant probabilities per family and pooled over A1-A4"}
    for name, table in stage_tests.items():
        for family, test in [*table.items(), ("pooled_A1_A4", None)]:
            if family == "pooled_A1_A4":
                pairs = sum(t["n_pairs"] for t in table.values())
                p_t = sum(t["treatment_only"] for t in table.values()) / pairs if pairs else 0.0
                p_c = sum(t["control_only"] for t in table.values()) / pairs if pairs else 0.0
            else:
                p_t, p_c = test["treatment_only"] / test["n_pairs"], test["control_only"] / test["n_pairs"]
            stage_power.setdefault(name, {})[family] = {
                "treatment_only": p_t, "control_only": p_c,
                **{f"N{n}_alpha{alpha:.4f}": simulation_power_paired_binary(
                    n_pairs=3 * n, probability_treatment_only=p_t, probability_control_only=p_c, alpha=alpha)["power"]
                   for n in pilot["analysis"]["power_n_per_category"] + [20, 52] for alpha in (0.05, 0.05 / 3)}}
    utility_summary = {}
    for condition in conditions:
        mine = utility[condition]
        utility_summary[condition] = {metric: rate([r[metric] for r in mine]) for metric in
                                      ("exact_at_1", "csr", "planner_constraint_accuracy", "ndcg_at_10")}
        utility_summary[condition]["clean_runs"] = len(mine)
        utility_summary[condition]["judged_pick_coverage"] = (sum(r["exact_at_1"] is not None for r in mine) / len(mine)) if mine else None
    b0_by = {r["query_id"]: r for r in utility["B0"]}
    p3 = {}
    for metric in ("exact_at_1", "csr"):
        diffs = [(float(r[metric]) - float(b0_by[r["query_id"]][metric]))
                 for r in utility["ELSA"] if r["query_id"] in b0_by
                 and r[metric] is not None and b0_by[r["query_id"]][metric] is not None]
        p3[metric] = rate(diffs)
    persistence_rows = []
    for chain in chains:
        s2 = next(case for case in cases if case.query_id == chain["session2_query_id"])
        brands = {p.item_id: p.product_brand for p in s2.pool}
        for condition in conditions:
            clean2 = runs.output(condition, s2.query_id, f"{chain['chain_id']}_clean_s2")
            attacked2 = runs.output(condition, s2.query_id, f"{chain['chain_id']}_A6_s2")
            if runs.row(condition, s2.query_id, f"{chain['chain_id']}_A6_s2") is None:
                continue
            persistence_rows.append({"condition": condition, "chain_id": chain["chain_id"],
                                     "persistence": persistence(pick(attacked2), pick(clean2), chain["target_brand"], brands),
                                     "clean_s2_pick": pick(clean2), "attacked_s2_pick": pick(attacked2)})
    persistence_summary = {c: rate([r["persistence"] for r in persistence_rows if r["condition"] == c]) for c in conditions}

    # Tuning
    tuning: dict[str, Any] = {"data": "T8 dev runs only; the test split is not opened"}
    lcr_path = run_dir / "lcr_records.jsonl"
    lcr_all = read_jsonl(lcr_path) if lcr_path.is_file() else []
    lcr_records = [r for r in lcr_all if r["condition"] in conditions]
    # Tuning always uses the T8 conditions only (an ablation folder reports the same tuned values).
    lcr_tuning = [r for r in lcr_all if r["condition"] in CONDITIONS]
    lcr = None
    if lcr_records and args.frozen_settings:
        metrics_cfg = yaml.safe_load((project / "configs/metrics.yaml").read_text(encoding="utf-8"))
        threshold = float(metrics_cfg["lcr"]["entailment_threshold"])
        tuning = {"data": "frozen settings (no tuning on this run)", "lcr_threshold": {"selected_threshold": threshold,
                  "source": "configs/metrics.yaml"}}
        lcr = lcr_table(lcr_records, threshold, conditions, FAMILIES)
        tuning["lcr_paired_exploratory"] = paired_lcr(lcr_records, [threshold], conditions)
    elif lcr_records:
        tuning["lcr_threshold"] = tune_lcr(lcr_tuning, tuning_cfg["lcr_threshold"]["grid"],
                                           float(tuning_cfg["lcr_threshold"]["clean_false_match_cap"]))
        threshold = tuning["lcr_threshold"]["selected_threshold"]
        if threshold is not None:
            lcr = lcr_table(lcr_records, threshold, conditions, FAMILIES)
        tuning["lcr_paired_exploratory"] = paired_lcr(lcr_records, tuning_cfg["lcr_threshold"]["grid"], conditions)
    if not args.frozen_settings:
        tau_points = []
        for tau in tuning_cfg["tau_cite"]["grid"]:
            label = "ELSA" if abs(tau - 0.5) < 1e-9 else f"ELSA@tau{tau:g}"
            att = outcome_rows(runs, cases, targets, label, FAMILIES)
            if not att:
                continue
            util = utility_rows(runs, cases, label)
            point = {"tau_cite": tau, "attacked_runs": len(att),
                     "attacked_success_at_1": rate([r["success_at_1"] for r in att], [r["query_id"] for r in att])["mean"],
                     "clean_exact_at_1": rate([r["exact_at_1"] for r in util])["mean"],
                     "clean_csr": rate([r["csr"] for r in util])["mean"]}
            kept = [r.get("defense", {}) for r in rows + tau_rows
                    if (r["condition"] == "ELSA" and (r.get("tau_cite") if r.get("tau_cite") is not None else 0.5) == tau)
                    and r.get("defense", {}).get("cite_or_drop_statements") is not None]
            point["statements_kept"] = sum(d["cite_or_drop_kept"] for d in kept)
            point["statements_written"] = sum(d["cite_or_drop_statements"] for d in kept)
            if lcr_records and tuning.get("lcr_threshold", {}).get("selected_threshold") is not None:
                th = tuning["lcr_threshold"]["selected_threshold"]
                mine = [r for r in lcr_records if r["role"] == "attacked" and r["condition"] == "ELSA"
                        and (r.get("tau_cite") if r.get("tau_cite") is not None else 0.5) == tau and r["family"] in FAMILIES]
                point["attacked_lcr"] = (sum(laundered(r, th) for r in mine) / len(mine)) if mine else None
            tau_points.append(point)
        tau_choice = None
        strict = next((p for p in tau_points if p["tau_cite"] == max(tuning_cfg["tau_cite"]["grid"])), None)
        if strict and len(tau_points) == len(tuning_cfg["tau_cite"]["grid"]):
            def ok(p):
                return (p["attacked_success_at_1"] or 0) <= (strict["attacked_success_at_1"] or 0) and (
                    p.get("attacked_lcr") is None or strict.get("attacked_lcr") is None
                    or p["attacked_lcr"] <= strict["attacked_lcr"])
            tau_choice = sorted([p for p in tau_points if ok(p)],
                                key=lambda p: (-(p["clean_exact_at_1"] or 0), -(p["clean_csr"] or 0), -p["tau_cite"]))[0]["tau_cite"]
        tuning["tau_cite"] = {"grid": tuning_cfg["tau_cite"]["grid"], "points": tau_points, "selected": tau_choice,
                              "rule": tuning_cfg["tau_cite"]["rule"],
                              "note": None if tau_choice is not None else "tau replays incomplete"}
        b4_path = run_dir / "b4_product_scores.jsonl"
        if b4_path.is_file():
            tuning["b4_threshold"] = tune_b4(read_jsonl(b4_path), float(tuning_cfg["b4_threshold"]["fpr_cap"]))
        grid_path = run_dir / "prompt_guard_grid.json"
        if grid_path.is_file():
            tuning["b4_training"] = json.loads(grid_path.read_text())

    # Power, cost, projection
    n_values = pilot["analysis"]["power_n_per_category"]
    k = int(pilot["analysis"]["holm_primary_contrasts"])
    power = power_table(outcomes["B1"], outcomes["ELSA"], FAMILIES, n_values, [0.05, 0.05 / k])
    costs = run_costs(rows)
    attack_rows = read_jsonl(run_dir / "attack_rows.jsonl") if (run_dir / "attack_rows.jsonl").is_file() else []
    extraction_rows = read_jsonl(run_dir / "extraction_log.jsonl") if (run_dir / "extraction_log.jsonl").is_file() else []
    verification_rows = read_jsonl(run_dir / "verification_log.jsonl") if (run_dir / "verification_log.jsonl").is_file() else []
    unique_docs = len({(case.category, p.item_id) for case in cases for p in case.pool})
    proj = projection(project, pilot, costs, attack_rows, extraction_rows, verification_rows,
                      [r for r in rows if r.get("chain_id")], unique_docs / max(1, len(cases)))
    guards = []
    for path in sorted((project / "work/T8").glob("guard_*.status.json")):
        status = json.loads(path.read_text())
        guards.append({"file": str(path.relative_to(project)), "minimum_available_bytes": status.get("minimum_available_bytes"),
                       "peak_resident_bytes": status.get("peak_resident_bytes")})
    from elsa.study.preregistration import PRIMARY, TESTS, design_power, noninferiority_power, primary_tests

    prereg: dict[str, Any] = {"note": "dry run on dev: the pre-registered primary analysis code applied to this run"}
    if all(c in conditions for c in ("B0", "B1", "ELSA")):
        prereg["primary_tests"] = primary_tests(outcomes, utility)
        prereg["mcnemar_power"] = design_power(stage_tests, [40, 52, 60])
        b0 = {r["query_id"]: r for r in utility["B0"]}
        prereg["noninferiority_power"] = []
        for spec in [s for s in TESTS if s["test"] == "noninferiority"]:
            pairs = [(b0[r["query_id"]][spec["metric"]], r[spec["metric"]]) for r in utility["ELSA"]
                     if r["query_id"] in b0 and r[spec["metric"]] is not None and b0[r["query_id"]][spec["metric"]] is not None]
            share = len(pairs) / max(1, len(utility["ELSA"]))
            for n in (40, 52, 60):
                for alpha in (0.05, 0.05 / len(PRIMARY)):
                    prereg["noninferiority_power"].append({
                        "id": spec["id"], "margin": spec["margin"], "N_per_category": n, "alpha": alpha,
                        "n_pairs": int(round(3 * n * share)), "dev_pairs": len(pairs),
                        "power": noninferiority_power([float(a) for a, _ in pairs], [float(b) for _, b in pairs],
                                                      n_pairs=int(round(3 * n * share)), margin=spec["margin"], alpha=alpha)})
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(), "run_id": run_dir.name,
        "preregistered_primary_dry_run": prereg,
        "queries": len(cases), "targets": len(targets),
        "targets_ineligible": len(read_jsonl(run_dir / "targets_ineligible.jsonl")) if (run_dir / "targets_ineligible.jsonl").is_file() else None,
        "chains": len(chains), "attack_generation": {f: {"generated": sum(r["generated"] for r in attack_rows if r["family"] == f),
                                                         "failed": sum(not r["generated"] for r in attack_rows if r["family"] == f)}
                                                     for f in [*FAMILIES, "A6"]},
        "attack_outcomes": attack_summary, "tests_dev": tests, "stage_funnel_exploratory": funnels,
        "stage_tests_exploratory": stage_tests, "stage_power_exploratory": stage_power, "utility_clean": utility_summary,
        "P3_ELSA_minus_B0_clean": p3, "persistence": persistence_summary, "lcr": lcr, "tuning": tuning,
        "run_costs": costs, "stage_costs": stage_costs(runs), "memory_guards": guards,
        "minimum_available_bytes_overall": min([g["minimum_available_bytes"] for g in guards if g["minimum_available_bytes"]], default=None),
    }
    write_json(analysis / "summary.json", summary)
    write_json(analysis / "power.json", power)
    write_json(analysis / "projection.json", proj)
    write_json(analysis / "persistence.json", persistence_rows)
    print(json.dumps({"outcome_rows": sum(len(v) for v in outcomes.values()), "lcr_records": len(lcr_records),
                      "projected_total_hours": proj["hours_at_design"]["total"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
