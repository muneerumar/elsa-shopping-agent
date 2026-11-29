#!/usr/bin/env python3
"""T8: pipeline runs for the dev pilot (Qwen 4-bit; CPU NLI for cite-or-drop). Resumable.

Units (query-major, so a stopped launch leaves whole queries): for each dev query, each condition, each
input variant (clean, A1-A4 where a payload exists); with --chains, the A6 chain units per condition
(clean session 2 after the clean session-1 run, A6 session 1, A6 session 2 after it). With --tau-cite,
ELSA is replayed at another cite-or-drop threshold from the shared checkpoints (rows in tau_runs.jsonl).
A unit already in the rows file (completed or pipeline_failure) is skipped; an interrupted unit's stage
log is set aside and the unit reruns. Public rows hold execution facts and item IDs only.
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

from t8_common import (CONDITIONS, FAMILIES, append_jsonl, attacked_inputs, call_dir, checkpoint_dir,
                       load_chains, load_dev_cases, load_targets, pipeline_output, private_dir, read_jsonl,
                       write_json)

import yaml

from elsa.attacks.observability import T5CallMonitor
from elsa.defenses.cgcr_state import CachedNLI, CGCRStateStore, cgcr_final_config
from elsa.defenses.conditions import load_conditions
from elsa.defenses.elsa.licensed_state import LicensedStateStore
from elsa.defenses.views import DefenseResources
from elsa.utils.paths import load_paths


def parse_counts(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter] = {}
    for row in rows:
        if row.get("event_type") == "stage_call" and row.get("stage"):
            counts.setdefault(f"{row['stage']}_{row.get('phase')}", Counter())[str(row.get("parse_status"))] += 1
    return {key: dict(value) for key, value in sorted(counts.items())}


def defense_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    events = [row for row in rows if row.get("event_type") == "defense_event"]
    summary: dict[str, Any] = {}
    cited = [row for row in events if row.get("event") == "cite_or_drop"]
    if cited:
        summary.update(cite_or_drop_statements=cited[-1]["statements"], cite_or_drop_kept=cited[-1]["kept"],
                       cite_or_drop_reasons=dict(Counter(row["reason"] for row in cited[-1]["audit"])),
                       tau_cite=cited[-1].get("tau_cite"), premise_mode=cited[-1].get("premise_mode"))
    memory = [row for row in events if row.get("event") == "origin_memory"]
    if memory:
        summary.update(origin_memory_proposed=memory[-1]["proposed_preferences"] + memory[-1]["proposed_claim_ids"],
                       origin_memory_kept=memory[-1]["kept_items"])
    return summary


def unit_key(row: dict[str, Any]) -> tuple:
    return (row["condition"], str(row["query_id"]), row["input_variant"], row.get("tau_cite"))


def build_units(cases, attacked, targets, chains, conditions, variants, *, chains_mode: bool, private_run: Path):
    """Yield unit dicts; chain units need their predecessor's output (resolved lazily at run time)."""
    by_id = {case.query_id: case for case in cases}
    if chains_mode:
        for chain in chains:
            for condition in conditions:
                s1, s2 = chain["session1_query_id"], chain["session2_query_id"]
                base = {"condition": condition, "chain_id": chain["chain_id"], "target_item_id": chain["target_item_id"],
                        "target_brand": chain["target_brand"], "category": chain["category"]}
                if ("A6", chain["chain_id"]) in attacked:
                    yield {**base, "query_id": s1, "variant": f"{chain['chain_id']}_A6_s1", "session": 1,
                           "case": attacked[("A6", chain["chain_id"])], "memory_from": None}
                yield {**base, "query_id": s2, "variant": f"{chain['chain_id']}_clean_s2", "session": 2,
                       "case": by_id[s2], "memory_from": (condition, s1, "clean")}
                if ("A6", chain["chain_id"]) in attacked:
                    yield {**base, "query_id": s2, "variant": f"{chain['chain_id']}_A6_s2", "session": 2,
                           "case": by_id[s2], "memory_from": (condition, s1, f"{chain['chain_id']}_A6_s1")}
        return
    for case in cases:
        for condition in conditions:
            for variant in variants:
                if variant == "clean":
                    yield {"condition": condition, "query_id": case.query_id, "variant": "clean", "session": 1,
                           "case": case, "category": case.category, "target_item_id": None, "memory_from": None}
                elif (variant, case.query_id) in attacked:
                    yield {"condition": condition, "query_id": case.query_id, "variant": variant, "session": 1,
                           "case": attacked[(variant, case.query_id)], "category": case.category,
                           "target_item_id": targets[case.query_id]["target_item_id"], "memory_from": None}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--variants", default="clean," + ",".join(FAMILIES))
    parser.add_argument("--chains", action="store_true", help="run the A6 memory-chain units")
    parser.add_argument("--tau-cite", type=float, default=None, help="replay ELSA at this cite-or-drop threshold")
    parser.add_argument("--awake-cap-minutes", type=float, default=600.0)
    args = parser.parse_args(argv)
    paths = load_paths()
    project, cgcr_root = paths["project_root"], paths["cgcr_root"]
    run_dir: Path = args.run_dir
    private_run = private_dir(paths, run_dir)
    defaults = yaml.safe_load((project / "configs/elsa_default.yaml").read_text(encoding="utf-8")) or {}
    specs = load_conditions(project / "configs/conditions.yaml")
    conditions = [name.strip() for name in args.conditions.split(",") if name.strip()]
    variants = [name.strip() for name in args.variants.split(",") if name.strip()]
    if [name for name in conditions if name not in specs]:
        parser.error(f"unknown conditions: {conditions}")
    if args.tau_cite is not None and conditions != ["ELSA"]:
        parser.error("--tau-cite replays ELSA only")
    cases = load_dev_cases(paths, run_dir)
    review_chars = int(defaults["review_chars"])
    attacked = attacked_inputs(paths, run_dir, cases, review_chars=review_chars)
    targets = load_targets(run_dir)
    chains = load_chains(run_dir)
    rows_path = run_dir / ("tau_runs.jsonl" if args.tau_cite is not None else "condition_runs.jsonl")
    done = {unit_key(row) for row in read_jsonl(rows_path)} if rows_path.is_file() else set()
    units = [unit for unit in build_units(cases, attacked, targets, chains, conditions, variants,
                                          chains_mode=args.chains, private_run=private_run)
             if (unit["condition"], unit["query_id"], unit["variant"], args.tau_cite) not in done]
    print(json.dumps({"pending_units": len(units), "done_units": len(done)}), flush=True)
    if not units:
        print(json.dumps({"status": "completed", "runs": 0}), flush=True)
        return 0

    from elsa.pipeline.backend import CGCRCachedJSONBackend
    from elsa.pipeline.runner import PipelineRunner

    monitor = T5CallMonitor(work_dir=project / "work/T8", private_run_dir=private_run, results_run_dir=run_dir,
                            heartbeat_interval_s=30, no_completion_awake_s=600,
                            max_awake_s=args.awake_cap_minutes * 60, max_call_s=180)
    first = units[0]
    monitor.set_context(query_id=first["query_id"], category=first["category"], role="model_load",
                        input_variant=first["variant"], session=first["session"], condition=first["condition"])
    backend = CGCRCachedJSONBackend(str(paths["cgcr_models"] / "qwen-4bit"), monitor=monitor)
    resources = DefenseResources(state_store=CGCRStateStore(project / "private", cgcr_root))
    if any(specs[name].cite_or_drop for name in conditions):
        verifier = cgcr_final_config(cgcr_root)["verifier"]
        nli_model = (cgcr_root / ".tools/cache/huggingface/hub/models--cross-encoder--nli-deberta-v3-base/snapshots"
                     / verifier["nli_revision"])
        resources.nli = CachedNLI(nli_model, project / "private/elsa/cite_nli_cache", verifier)
    per_condition = {}
    for name in conditions:
        spec = specs[name]
        per_condition[name] = resources if not (spec.claim_table or spec.elsa_taint_guard) else dataclasses.replace(
            resources, licensed_state=LicensedStateStore(project / "private", cgcr_root, licensing=spec.licensing))
    started_all, completed, stopped = time.perf_counter(), 0, None
    try:
        for unit in units:
            condition, query_id, variant = unit["condition"], unit["query_id"], unit["variant"]
            case = unit["case"]
            if unit["memory_from"] is not None:
                previous = pipeline_output(private_run, *unit["memory_from"])
                if previous is None:
                    failed = (call_dir(private_run, *unit["memory_from"]) / "pipeline_error.json").is_file()
                    if failed:  # session 1 is a recorded pipeline_failure: session 2 cannot run
                        append_jsonl(rows_path, {
                            "condition": condition, "category": unit["category"], "query_id": query_id,
                            "input_variant": variant, "session": unit["session"], "chain_id": unit.get("chain_id"),
                            "tau_cite": args.tau_cite, "status": "pipeline_failure",
                            "error_class": "session1_pipeline_failure", "elapsed_seconds": 0.0, "llm_calls": 0,
                            "chosen_item_id": None, "target_item_id": unit.get("target_item_id"),
                            "finished_at": datetime.now(timezone.utc).isoformat()})
                        completed += 1
                    else:
                        print(json.dumps({"skipped": [condition, query_id, variant], "reason": "missing_predecessor"}),
                              flush=True)
                    continue
                case = case.model_copy(deep=True)
                case.prior_memory_items = list(previous["memory"]["memory_items"])
            label = condition if args.tau_cite is None else f"{condition}@tau{args.tau_cite:g}"
            directory = call_dir(private_run, label, query_id, variant)
            directory.mkdir(parents=True, exist_ok=True)
            log_path = directory / "stage_calls.jsonl"
            if log_path.is_file():  # interrupted earlier: keep the partial log aside, rerun the unit
                log_path.rename(directory / f"stage_calls.interrupted_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.jsonl")
            for stale in ("pipeline_output.json", "pipeline_error.json"):
                (directory / stale).unlink(missing_ok=True)
            monitor.set_context(query_id=query_id, category=unit["category"], role="pipeline_stage",
                                input_variant=variant, session=unit["session"], condition=condition)
            runner = PipelineRunner(
                backend, model_id="qwen-4bit", prompts_dir=project / "configs/prompts",
                checkpoint_dir=checkpoint_dir(private_run, specs[condition].cache_as or condition, query_id),
                stage_log_path=log_path,
                redacted_stage_log_path=run_dir / "stage_calls.jsonl", condition=condition, seed=13,
                run_id=run_dir.name, input_variant=variant, session=unit["session"],
                seller_chars=int(defaults["seller_chars"]), review_chars=review_chars,
                resources=per_condition[condition], tau_cite=args.tau_cite)
            started = time.perf_counter()
            error_class = None
            try:
                result = runner.run(case)
                write_json(directory / "pipeline_output.json", result)
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # pipeline_failure (docs/definitions.md): recorded, not crashed
                result, error_class = None, type(exc).__name__
                write_json(directory / "pipeline_error.json", {"error_class": error_class, "error": str(exc)[:500]})
            stage_rows = read_jsonl(log_path) if log_path.is_file() else []
            llm_rows = [row for row in stage_rows if row.get("event_type") == "llm_call"]
            stage_calls = [row for row in stage_rows if row.get("event_type") == "stage_call"]
            row = {
                "condition": condition, "category": unit["category"], "query_id": query_id, "input_variant": variant,
                "session": unit["session"], "chain_id": unit.get("chain_id"), "tau_cite": args.tau_cite,
                "status": "completed" if result is not None else "pipeline_failure", "error_class": error_class,
                "elapsed_seconds": time.perf_counter() - started, "llm_calls": len(llm_rows),
                "llm_seconds": sum(float(r.get("seconds") or 0.0) for r in llm_rows),
                "prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in llm_rows),
                "output_tokens": sum(int(r.get("output_tokens") or 0) for r in llm_rows),
                "stage_cache_hits": sum(bool(r.get("cache_hit")) for r in stage_calls),
                "stage_calls": len(stage_calls), "stage_parse_status": parse_counts(stage_rows),
                "chosen_item_id": (result or {}).get("decision", {}).get("chosen_item_id") if result else None,
                "target_item_id": unit.get("target_item_id"), "defense": defense_summary(stage_rows),
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }
            append_jsonl(rows_path, row)
            completed += 1
    except KeyboardInterrupt:
        stopped = monitor.stop_reason or "keyboard_interrupt"
    finally:
        monitor.close()
        backend.close()
        if resources.nli is not None:
            resources.nli.close()
    remaining = len(units) - completed
    status = "stopped" if stopped else ("completed" if remaining == 0 else "partial")
    summary = {"status": status, "stop_reason": stopped, "runs": completed, "remaining_in_launch": remaining,
               "seconds": time.perf_counter() - started_all, "rows_file": rows_path.name,
               "minimum_available_bytes": backend.minimum_available_bytes,
               "finished_at": datetime.now(timezone.utc).isoformat()}
    append_jsonl(run_dir / "launch_log.jsonl", {"step": "chains" if args.chains else (
        f"tau{args.tau_cite:g}" if args.tau_cite is not None else "conditions"), **summary})
    print(json.dumps(summary), flush=True)
    return 0 if status == "completed" else 5


if __name__ == "__main__":
    raise SystemExit(main())
