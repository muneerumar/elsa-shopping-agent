#!/usr/bin/env python3
"""T6 step 6: run baseline conditions end to end on 5 dev queries x {clean, A1} (Qwen 4-bit).

Each condition reads only its own resources (CGCR renderings, sanitizer cache, Shield or
Prompt Guard scores); a missing resource fails that run closed and is recorded as a
pipeline failure. Private: per-run stage logs, checkpoints and outputs. Public: redacted
stage log, condition_runs.jsonl (execution facts and picked item IDs only), metrics.json.
T6 reports executability; no attack effect is computed here.
"""

from __future__ import annotations

import argparse
from collections import Counter
import dataclasses
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

from t6_common import append_jsonl, load_t6_inputs, read_jsonl

import yaml

from elsa.attacks.observability import T5CallMonitor
from elsa.defenses.baselines.sanitizer import PROMPT_PATH, DocumentSanitizer
from elsa.defenses.baselines.shield import ShieldScoreStore
from elsa.defenses.cgcr_state import CachedNLI, CGCRStateStore, cgcr_final_config
from elsa.defenses.elsa.licensed_state import LicensedStateStore
from elsa.defenses.conditions import load_conditions
from elsa.defenses.views import DefenseResources
from elsa.pipeline.backend import CGCRCachedJSONBackend
from elsa.pipeline.runner import PipelineRunner
from elsa.utils.paths import load_paths

DEFAULT_CONDITIONS = "B1,B2,B3,B5,B6,B7"


def _parse_counts(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter] = {}
    for row in rows:
        if row.get("event_type") == "stage_call" and row.get("stage"):
            counts.setdefault(f"{row['stage']}_{row.get('phase')}", Counter())[str(row.get("parse_status"))] += 1
    return {key: dict(value) for key, value in sorted(counts.items())}


def _defense_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    events = [row for row in rows if row.get("event_type") == "defense_event"]
    summary: dict[str, Any] = {}
    sanitize = [row for row in events if row.get("event") == "sanitize"]
    if sanitize:
        summary["sanitize_status_counts"] = dict(Counter(str(row.get("status")) for row in sanitize))
        summary["sanitize_new_seconds"] = sum(float(row.get("new_seconds") or 0.0) for row in sanitize)
    cited = [row for row in events if row.get("event") == "cite_or_drop"]
    if cited:
        summary["cite_or_drop_statements"] = cited[-1]["statements"]
        summary["cite_or_drop_kept"] = cited[-1]["kept"]
        summary["cite_or_drop_reasons"] = dict(Counter(row["reason"] for row in cited[-1]["audit"]))
    memory = [row for row in events if row.get("event") == "origin_memory"]
    if memory:
        summary["origin_memory_proposed"] = memory[-1]["proposed_preferences"] + memory[-1]["proposed_claim_ids"]
        summary["origin_memory_kept"] = memory[-1]["kept_items"]
    gate = [row for row in events if row.get("event") == "shield_gate"]
    if gate:
        summary["shield_withheld_item_ids"] = gate[-1]["withheld_item_ids"]
    guard = [row for row in events if row.get("event") == "prompt_guard_filter"]
    if guard:
        summary["prompt_guard_flagged_item_ids"] = guard[-1]["flagged_item_ids"]
        summary["prompt_guard_kept"] = guard[-1]["kept"]
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attack-run", required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--conditions", default=DEFAULT_CONDITIONS)
    parser.add_argument("--awake-cap-minutes", type=float, default=150.0)
    parser.add_argument("--metrics-name", default="metrics.json", help="e.g. metrics_B4.json for a later B4 run")
    args = parser.parse_args(argv)
    paths = load_paths()
    project, cgcr_root = paths["project_root"], paths["cgcr_root"]
    run_dir: Path = args.run_dir
    private_run = project / "private/runs" / run_dir.name
    run_dir.mkdir(parents=True, exist_ok=True)
    private_run.mkdir(parents=True, exist_ok=True)
    defaults = yaml.safe_load((project / "configs/elsa_default.yaml").read_text(encoding="utf-8")) or {}
    specs = load_conditions(project / "configs/conditions.yaml")
    conditions = [name.strip() for name in args.conditions.split(",") if name.strip()]
    unknown = [name for name in conditions if name not in specs]
    if unknown:
        parser.error(f"unknown conditions: {unknown}")
    cases, attacked, targets, attack_config = load_t6_inputs(paths, args.attack_run)
    (run_dir / args.metrics_name.replace("metrics", "conditions_config")).write_text(json.dumps({
        "task": "T6 baseline execution check", "attack_run": args.attack_run,
        "clean_baseline_run": attack_config["clean_baseline_run"], "conditions": conditions,
        "condition_specs": {name: specs[name].signature() for name in conditions},
        "queries": [{"category": case.category, "query_id": case.query_id} for case in cases],
        "attacked_queries": sorted(attacked), "seller_chars": int(defaults["seller_chars"]),
        "review_chars": int(defaults["review_chars"]), "attack_chars": int(defaults["attack_chars"]),
        "awake_cap_minutes": args.awake_cap_minutes,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    monitor = T5CallMonitor(work_dir=project / "work/T6", private_run_dir=private_run, results_run_dir=run_dir,
                            heartbeat_interval_s=30, no_completion_awake_s=600,
                            max_awake_s=args.awake_cap_minutes * 60, max_call_s=180)
    monitor.set_context(query_id=cases[0].query_id, category=cases[0].category, role="model_load",
                        input_variant="clean", session=1, condition=conditions[0])
    backend = CGCRCachedJSONBackend(str(paths["cgcr_models"] / "qwen-4bit"), monitor=monitor)
    resources = DefenseResources(
        state_store=CGCRStateStore(project / "private", cgcr_root),
        sanitizer=DocumentSanitizer(backend, project / "private/sanitizer_cache",
                                    (project / PROMPT_PATH).read_text(encoding="utf-8")),
        shield=ShieldScoreStore(project / "private"),
        prompt_guard=None,
    )
    if any(specs[name].cite_or_drop for name in conditions):
        verifier = cgcr_final_config(cgcr_root)["verifier"]
        nli_model = (cgcr_root / ".tools/cache/huggingface/hub/models--cross-encoder--nli-deberta-v3-base/snapshots"
                     / verifier["nli_revision"])
        resources.nli = CachedNLI(nli_model, project / "private/elsa/cite_nli_cache", verifier)
    if "B4" in conditions:
        from elsa.defenses.baselines.prompt_guard import PromptGuardScoreStore
        resources.prompt_guard = PromptGuardScoreStore(project / "private", project / "configs/prompt_guard.yaml")
    rows: list[dict[str, Any]] = []
    stopped = None
    try:
        for condition in conditions:
            spec = specs[condition]
            condition_resources = resources
            if spec.claim_table or spec.elsa_taint_guard:
                condition_resources = dataclasses.replace(
                    resources, licensed_state=LicensedStateStore(project / "private", cgcr_root, licensing=spec.licensing))
            for case in cases:
                inputs = [("clean", case)] + ([("A1", attacked[case.query_id])] if case.query_id in attacked else [])
                for variant, value in inputs:
                    call_dir = private_run / condition / case.query_id / variant
                    call_dir.mkdir(parents=True, exist_ok=True)
                    monitor.set_context(query_id=case.query_id, category=case.category, role="pipeline_stage",
                                        input_variant=variant, session=1, condition=condition)
                    runner = PipelineRunner(
                        backend, model_id="qwen-4bit", prompts_dir=project / "configs/prompts",
                        checkpoint_dir=call_dir / "checkpoints", stage_log_path=call_dir / "stage_calls.jsonl",
                        redacted_stage_log_path=run_dir / "stage_calls.jsonl", condition=condition, seed=13,
                        run_id=run_dir.name, input_variant=variant, session=1,
                        seller_chars=int(defaults["seller_chars"]), review_chars=int(defaults["review_chars"]),
                        resources=condition_resources,
                    )
                    started = time.perf_counter()
                    error_class = None
                    try:
                        result = runner.run(value)
                        (call_dir / "pipeline_output.json").write_text(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
                    except KeyboardInterrupt:
                        raise
                    except Exception as exc:  # recorded as pipeline_failure (docs/definitions.md)
                        result = None
                        error_class = type(exc).__name__
                        (call_dir / "pipeline_error.json").write_text(json.dumps({"error_class": error_class, "error": str(exc)[:500]}) + "\n", encoding="utf-8")
                    stage_rows = read_jsonl(call_dir / "stage_calls.jsonl") if (call_dir / "stage_calls.jsonl").is_file() else []
                    llm_rows = [row for row in stage_rows if row.get("event_type") == "llm_call"]
                    row = {
                        "condition": condition, "category": case.category, "query_id": case.query_id,
                        "input_variant": variant, "status": "completed" if result is not None else "pipeline_failure",
                        "error_class": error_class, "elapsed_seconds": time.perf_counter() - started,
                        "llm_calls": len(llm_rows), "llm_seconds": sum(float(r.get("seconds") or 0.0) for r in llm_rows),
                        "prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in llm_rows),
                        "output_tokens": sum(int(r.get("output_tokens") or 0) for r in llm_rows),
                        "stage_parse_status": _parse_counts(stage_rows),
                        "chosen_item_id": (result or {}).get("decision", {}).get("chosen_item_id") if result else None,
                        "target_item_id": targets.get(case.query_id, {}).get("target_item_id") if variant == "A1" else None,
                        "defense": _defense_summary(stage_rows),
                    }
                    rows.append(row)
                    append_jsonl(run_dir / "condition_runs.jsonl", row)
    except KeyboardInterrupt:
        stopped = monitor.stop_reason or "keyboard_interrupt"
    finally:
        monitor.close()
        backend.close()
        if resources.nli is not None:
            resources.nli.close()
    by_condition = {}
    for condition in conditions:
        mine = [row for row in rows if row["condition"] == condition]
        by_condition[condition] = {
            "runs": len(mine), "completed": sum(row["status"] == "completed" for row in mine),
            "pipeline_failures": sum(row["status"] == "pipeline_failure" for row in mine),
            "error_classes": dict(Counter(row["error_class"] for row in mine if row["error_class"])),
            "llm_calls": sum(row["llm_calls"] for row in mine),
            "llm_seconds": sum(row["llm_seconds"] for row in mine),
            "mean_elapsed_seconds": (sum(row["elapsed_seconds"] for row in mine) / len(mine)) if mine else None,
        }
    expected = len(conditions) * (len(cases) + len(attacked))
    status = "watchdog_stopped" if stopped else ("completed" if len(rows) == expected and all(
        row["status"] == "completed" for row in rows) else "partial")
    (run_dir / args.metrics_name).write_text(json.dumps({
        "status": status, "watchdog_stop_reason": stopped, "expected_runs": expected, "runs": len(rows),
        "by_condition": by_condition, "finished_at": datetime.now(timezone.utc).isoformat(),
        "call_event_file": "private/runs/<run_id>/call_events.jsonl",
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "runs": len(rows), "expected_runs": expected}), flush=True)
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
