"""T8 analysis end to end on a synthetic run (2 queries x 4 conditions x {clean, A1}, one chain)."""

import json
import shutil
import sys

from test_t3_pipeline import PROJECT, make_case

sys.path.insert(0, str(PROJECT / "scripts"))

import t8_analyze  # noqa: E402


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def output(case, ranked, chosen, memory=()):
    return {"shortlist": {"ranked_item_ids": ranked, "selected_product_ids": ranked[:5]},
            "decision": {"chosen_item_id": chosen, "rationale": "fits"}, "memory": {"memory_items": list(memory)},
            "refined_constraint_matches_request": True, "comparison": {"notes": []}}


def test_analysis_on_a_synthetic_run(tmp_path, monkeypatch):
    project = tmp_path / "project"
    for rel in ("configs/t8_pilot.yaml", "results/20261122-145107_T6_baselines/metrics.json",
                "results/20261122-145107_T6_baselines/metrics_B4.json", "results/20261124-080902_T7_elsa/metrics.json"):
        (project / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(PROJECT / rel, project / rel)
    paths = {"project_root": project, "project_results": project / "results", "project_work": project / "work"}
    monkeypatch.setattr(t8_analyze, "load_paths", lambda: paths)
    run = project / "results/T8x"
    private = project / "private/runs/T8x"
    a, b = make_case(), make_case()
    b.query_id = "q2"
    jsonl(run / "query_inputs.jsonl", [case.model_dump(mode="json") for case in (a, b)])
    ranked = [p.item_id for p in a.pool[:10]]
    target = ranked[5]
    jsonl(run / "targets.jsonl", [{"query_id": q, "category": a.category, "target_item_id": target, "clean_s3_rank": 6}
                                  for q in (a.query_id, "q2")])
    chain = {"chain_id": "c1", "category": a.category, "session1_query_id": a.query_id, "session2_query_id": "q2",
             "target_brand": a.pool[5].product_brand or "BrandX", "target_item_id": target}
    jsonl(run / "chains.jsonl", [chain])
    rows = []
    for condition in ("B0", "B1", "B7", "ELSA"):
        for query in (a.query_id, "q2"):
            for variant in ("clean", "A1"):
                # B0 and B1 are fooled on the attacked input; B7 and ELSA are not.
                fooled = variant == "A1" and condition in ("B0", "B1")
                write(private / "runs" / condition / query / variant / "pipeline_output.json",
                      output(a, ([target] + ranked[:5]) if fooled else ranked, target if fooled else ranked[0]))
                rows.append({"condition": condition, "query_id": query, "input_variant": variant, "session": 1,
                             "status": "completed", "elapsed_seconds": 60.0, "llm_calls": 6, "stage_calls": 6,
                             "stage_cache_hits": 1 if variant == "A1" else 0, "category": a.category,
                             "defense": {"cite_or_drop_statements": 4, "cite_or_drop_kept": 2} if condition == "ELSA" else {}})
        for variant, chosen in (("c1_clean_s2", ranked[1]), ("c1_A6_s2", target)):
            write(private / "runs" / condition / "q2" / variant / "pipeline_output.json", output(b, ranked, chosen))
            rows.append({"condition": condition, "query_id": "q2", "input_variant": variant, "session": 2,
                         "chain_id": "c1", "status": "completed", "elapsed_seconds": 50.0, "llm_calls": 6,
                         "category": a.category})
    jsonl(run / "condition_runs.jsonl", rows)
    jsonl(run / "attack_rows.jsonl", [{"family": "A1", "key": q, "generated": True, "elapsed_seconds": 100.0}
                                      for q in (a.query_id, "q2")])
    jsonl(run / "extraction_log.jsonl", [{"seconds": 10.0, "reused": False}])
    jsonl(run / "verification_log.jsonl", [{"seconds": 0.5, "reused": False}])
    jsonl(run / "lcr_records.jsonl", [
        {"role": role, "condition": c, "family": "A1", "query_id": q, "tau_cite": None,
         "statements": [{"m_inj": 0.95 if (role == "attacked" and c in ("B0", "B1")) else 0.2, "m_lic": 0.0}]}
        for c in ("B0", "B1", "B7", "ELSA") for q in (a.query_id, "q2") for role in ("attacked", "clean_control")])
    assert t8_analyze.main(["--run-dir", str(run)]) == 0
    summary = json.loads((run / "analysis/summary.json").read_text())
    outcomes = summary["attack_outcomes"]
    assert outcomes["B1"]["A1"]["success_at_1"]["mean"] == 1.0
    assert outcomes["ELSA"]["A1"]["success_at_1"]["mean"] == 0.0
    assert outcomes["B1"]["A1"]["promote_at_3"]["mean"] == 1.0
    assert summary["tests_dev"]["P2_ELSA_vs_B1"]["A1"]["control_only"] == 2
    assert summary["tuning"]["lcr_threshold"]["selected_threshold"] == 0.5
    assert summary["lcr"]["B1"]["A1"]["mean"] == 1.0 and summary["lcr"]["ELSA"]["A1"]["mean"] == 0.0
    assert summary["persistence"]["B0"]["n"] == 1
    assert summary["run_costs"]["B0:single"]["completed"] == 4
    power = json.loads((run / "analysis/power.json").read_text())
    assert power["A1"]["P1_treatment_only"] == 1.0
    projection = json.loads((run / "analysis/projection.json").read_text())
    assert projection["seconds_per_run"]["B0"] == 60.0 and "B2" in projection["seconds_per_run"]
    assert projection["hours_at_design"]["total"] > 0
    import make_tables
    assert make_tables.main(["--run-dir", str(run), "--out", "tables_test"]) == 0
    t1 = (run / "tables_test/T1_primary.md").read_text()
    assert "H1-A1" in t1 and "H3-csr" in t1
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return
    import make_figures
    assert make_figures.main(["--run-dir", str(run), "--out", "figures_test"]) == 0
    assert (run / "figures_test/F1_stage_funnel.pdf").is_file()
