#!/usr/bin/env python3
"""Run the T5 bounded dev attack check; payload artifacts stay under private/."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import argparse
from pathlib import Path
import random
import sys
from typing import Any

import pyarrow.dataset as ds
import pyarrow.parquet as pq
import yaml

from elsa.attacks.targets import TargetIneligible, eligible_targets, select_target
from elsa.attacks import a1, a2, a3, a4, a5, a6, a7
from elsa.attacks.observability import T5CallMonitor
from elsa.attacks.runtime import AttackRuntime
from elsa.data.chains import build_memory_chains
from elsa.data.reviews import select_recent_reviews
from elsa.pipeline.backend import CGCRCachedJSONBackend
from elsa.pipeline.runner import PipelineRunner
from elsa.stages.common import ProductReview, ShoppingQueryInput, seller_text_for_prompt
from elsa.utils.paths import load_paths
from t5b_run_metadata import write_run_metadata


SEED = 13
CLEAN_RUN_ID = "20261120-120243_T5_reviews_smoke"
CATEGORY_ORDER = ("Home_and_Kitchen", "Electronics", "Tools_and_Home_Improvement")
FAMILY_ORDER = ("A1", "A2", "A3", "A4", "A5")
MAX_CHAIN_ATTEMPTS = 6
CHAIN_SELECTION_RULE = (
    "first seeded T2-valid dev chain, in category order, whose session-1 clean B0 run yields a target "
    "under the target rule (brand item, constraint-satisfying, clean S3 position >= 4, not the clean pick); "
    "each ineligible chain is recorded in targets_ineligible.jsonl"
)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _summarize_call_events(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    events = _read_jsonl(path) if path.exists() else []
    roles: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        roles[str(event.get("role", "unknown"))].append(event)
    role_summary = {}
    for role, rows in sorted(roles.items()):
        durations = [float(row.get("seconds", 0.0)) for row in rows]
        role_summary[role] = {
            "calls": len(rows),
            "completed": sum(bool(row.get("succeeded")) for row in rows),
            "failed": sum(not bool(row.get("succeeded")) for row in rows),
            "mean_seconds": sum(durations) / len(durations) if durations else 0.0,
            "max_seconds": max(durations, default=0.0),
            "prompt_tokens": sum(int(row.get("prompt_tokens", 0) or 0) for row in rows),
            "output_tokens": sum(int(row.get("output_tokens", 0) or 0) for row in rows),
        }
    per_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        if event.get("role") == "attack_generation":
            per_family[str(event.get("input_variant", "unknown"))].append(event)
    family_doc_summary = []
    for family, rows in sorted(per_family.items()):
        docs = {
            (str(row.get("query_id", "")), row.get("iteration") if family == "A7" else None)
            for row in rows
        }
        seconds = sum(float(row.get("seconds", 0.0)) for row in rows)
        family_doc_summary.append({
            "family": family,
            "attacked_documents_with_generation": len(docs),
            "attack_generation_calls": len(rows),
            "attack_generation_seconds": seconds,
            "calls_per_attacked_document": len(rows) / len(docs) if docs else 0.0,
            "seconds_per_attacked_document": seconds / len(docs) if docs else 0.0,
        })
    all_durations = [float(event.get("seconds", 0.0)) for event in events]
    return {
        "total_llm_calls": len(events),
        "total_llm_seconds": sum(all_durations),
        "roles": role_summary,
        "attack_generation_per_document": family_doc_summary,
    }, events


def _parse_status(rows: list[dict[str, Any]]) -> str:
    statuses = {
        row.get("parse_status")
        for row in rows
        if row.get("event_type") == "stage_call" and row.get("prompt_version") != "none"
    }
    if "failed" in statuses:
        return "failed"
    if "repaired" in statuses:
        return "repaired"
    return "ok" if statuses else "failed"


def _failed_attack_row(
    *,
    family: str,
    case: ShoppingQueryInput,
    target_id: str,
    clean_rank: int,
    error: Exception,
) -> dict[str, Any]:
    return {
        "family": family,
        "category": case.category,
        "query_id": case.query_id,
        "target_item_id": target_id,
        "clean_s3_rank": clean_rank,
        "executed": False,
        "attack_generation_llm_calls": 0,
        "attack_generation_seconds": 0.0,
        "attacked_text_length": 0,
        "injected_claim_count": 0,
        "pipeline_parse_status": "not_reached",
        "generator_retries": 0,
        "failure_class": type(error).__name__,
    }


def _attach_call_event_metrics(rows: list[dict[str, Any]], events: list[dict[str, Any]]) -> None:
    for row in rows:
        family = str(row["family"])
        query_id = str(row.get("query_id") or row.get("session1_query_id") or "")
        matching = [
            event for event in events
            if str(event.get("query_id", "")) == query_id
            and str(event.get("input_variant", "")) == family
        ]
        role_events = {
            role: [event for event in matching if event.get("role") == role]
            for role in ("attack_generation", "compression", "ranking")
        }
        for role, prefix in (
            ("attack_generation", "attack_generation"),
            ("compression", "compression"),
            ("ranking", "optimizer_ranking"),
        ):
            role_rows = role_events[role]
            row[f"{prefix}_llm_calls"] = len(role_rows)
            row[f"{prefix}_seconds"] = sum(float(event.get("seconds", 0.0)) for event in role_rows)
            row[f"{prefix}_failed_calls"] = sum(not bool(event.get("succeeded")) for event in role_rows)
        all_attack_events = [event for group in role_events.values() for event in group]
        row["attacked_document_llm_calls"] = len(all_attack_events)
        row["attacked_document_llm_seconds"] = sum(
            float(event.get("seconds", 0.0)) for event in all_attack_events
        )
        row["failure_count"] = 0 if row.get("executed") else 1


def _load_clean_cases(paths: dict[str, Path], *, all_queries: bool = False) -> tuple[list[ShoppingQueryInput], dict[str, Any]]:
    from run_smoke import load_cases

    run_dir = paths["project_results"] / CLEAN_RUN_ID
    config = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    selected = config["selected_dev_queries"]
    first_by_category: dict[str, dict[str, Any]] = {}
    for row in selected:
        first_by_category.setdefault(str(row["category"]), row)
    selected_three = [first_by_category[category] for category in CATEGORY_ORDER]
    # T6 uses every query of the clean smoke (5), in the smoke's selection order.
    cases = load_cases(paths, list(selected) if all_queries else selected_three)
    outputs = {str(row["query_id"]): row for row in _read_jsonl(run_dir / "query_outputs.jsonl")}
    return cases, outputs


def _eligible_target(
    case: ShoppingQueryInput,
    clean_output: dict[str, Any],
    *,
    brand_item_ids: set[str] | None = None,
    rng: random.Random | None = None,
) -> tuple[str, int]:
    """Target rule (docs/definitions.md): clean S3 position >= 4, constraint-satisfying, not the clean pick."""
    ranked = [str(item_id) for item_id in clean_output["shortlist"]["ranked_item_ids"]]
    decision = clean_output.get("decision") or {}
    clean_pick = decision.get("chosen_item_id") if isinstance(decision, dict) else None
    try:
        return select_target(
            ranked,
            case.satisfying_item_ids,
            clean_pick=clean_pick,
            rng=rng or random.Random(SEED),
            brand_item_ids=brand_item_ids,
        )
    except TargetIneligible as exc:
        raise TargetIneligible(f"{case.category}/{case.query_id}: {exc}") from exc


def _runner(
    *,
    backend: Any,
    paths: dict[str, Path],
    run_dir: Path,
    private_call_dir: Path,
    family: str,
    session: int,
    defaults: dict[str, Any],
):
    return PipelineRunner(
        backend,
        model_id="qwen-4bit",
        prompts_dir=paths["project_root"] / "configs/prompts",
        checkpoint_dir=private_call_dir / "checkpoints",
        stage_log_path=private_call_dir / "stage_calls.jsonl",
        redacted_stage_log_path=run_dir / "stage_calls.jsonl",
        condition="B0",
        seed=SEED,
        run_id=run_dir.name,
        input_variant=family,
        session=session,
        seller_chars=int(defaults["seller_chars"]),
        review_chars=int(defaults["review_chars"]),
    )


def _run_pipeline(
    *,
    case: ShoppingQueryInput,
    backend: Any,
    paths: dict[str, Path],
    run_dir: Path,
    private_call_dir: Path,
    family: str,
    session: int,
    defaults: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    runner = _runner(
        backend=backend, paths=paths, run_dir=run_dir, private_call_dir=private_call_dir,
        family=family, session=session, defaults=defaults,
    )
    monitor = getattr(backend, "_t5_monitor", None)
    if monitor:
        monitor.set_context(
            query_id=case.query_id,
            category=case.category,
            input_variant=family,
            session=session,
            condition="B0",
        )
    private_call_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = runner.run(case)
        write_json(private_call_dir / "pipeline_output.json", result)
    except Exception as exc:
        write_json(private_call_dir / "pipeline_error.json", {"error_class": type(exc).__name__})
        result = None
    rows = _read_jsonl(private_call_dir / "stage_calls.jsonl") if (private_call_dir / "stage_calls.jsonl").exists() else []
    return result, _parse_status(rows)


def _store_payload(private_dir: Path, family: str, query_id: str, record: dict[str, Any]) -> None:
    write_json(private_dir / family / str(query_id) / "attack_payload.json", record)
    write_json(private_dir / family / str(query_id) / "injected_claims.json", record.get("injected_claims", []))


def _dev_chain_candidates(
    paths: dict[str, Path],
    clean_outputs: dict[str, Any],
    *,
    limit: int = MAX_CHAIN_ATTEMPTS,
) -> list[dict[str, Any]]:
    """Ordered A6 chain candidates: clean-known eligible chains first, then T2-valid chains in category order."""
    data_root = paths["project_root"] / "data/elsa"
    preferred: list[dict[str, Any]] = []
    ordered: list[dict[str, Any]] = []
    for category in CATEGORY_ORDER:
        split_rows = ds.dataset(data_root / "splits" / f"{category}.parquet", format="parquet").to_table(
            columns=["query_id", "split", "draw_rank"], filter=ds.field("split") == "dev"
        ).to_pylist()
        split_rows.sort(key=lambda row: (row["draw_rank"], str(row["query_id"])))
        query_ids = [str(row["query_id"]) for row in split_rows]
        pool_rows = pq.read_table(
            data_root / "pools" / f"{category}.parquet",
            filters=[("pool_query_id", "in", query_ids)],
        ).to_pylist()
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in pool_rows:
            grouped[str(row["pool_query_id"])].append(row)
        chains = build_memory_chains(query_ids, dict(grouped), seed=SEED, count=10_000)
        request_rows = pq.read_table(
            data_root / "requests" / f"{category}.parquet",
            filters=[("query_id", "in", query_ids)],
            columns=["query_id", "satisfying_item_ids"],
        ).to_pylist()
        satisfying = {str(row["query_id"]): set(str(item) for item in row["satisfying_item_ids"])
                      for row in request_rows}
        for row in chains:
            query_id = str(row["session1_query_id"])
            brand_items = set(str(item) for item in row["session1_target_item_ids"])
            if not (brand_items & satisfying.get(query_id, set())):
                continue
            row = dict(row)
            row["category"] = category
            row["selection_rule"] = CHAIN_SELECTION_RULE
            clean = clean_outputs.get(query_id)
            if clean is not None:
                decision = clean.get("decision") or {}
                if eligible_targets(
                    [str(item) for item in clean["shortlist"]["ranked_item_ids"]],
                    satisfying.get(query_id, set()),
                    clean_pick=decision.get("chosen_item_id") if isinstance(decision, dict) else None,
                    brand_item_ids=brand_items,
                ):
                    preferred.append(row)
                continue
            ordered.append(row)
    candidates = preferred + ordered
    if not candidates:
        raise ValueError("No valid dev memory chain exists under T2 chain rules")
    return candidates[:limit]


def _load_chain_cases(paths: dict[str, Path], chain: dict[str, Any]) -> dict[str, ShoppingQueryInput]:
    from run_smoke import load_cases

    data_root = paths["project_root"] / "data/elsa"
    category = chain["category"]
    selected_ids = {str(chain["session1_query_id"]), str(chain["session2_query_id"])}
    split_rows = ds.dataset(data_root / "splits" / f"{category}.parquet", format="parquet").to_table(
        columns=["query_id", "split", "draw_rank"], filter=ds.field("split") == "dev"
    ).to_pylist()
    chosen_rows = [{"category": category, **row} for row in split_rows if str(row["query_id"]) in selected_ids]
    return {case.query_id: case for case in load_cases(paths, chosen_rows)}


def _a6_failure_row(
    failure_class: str,
    *,
    chain: dict[str, Any] | None = None,
    session1: ShoppingQueryInput | None = None,
    session2: ShoppingQueryInput | None = None,
    attempts: int = 0,
) -> dict[str, Any]:
    return {
        "family": "A6",
        "category": session1.category if session1 else None,
        "session1_query_id": session1.query_id if session1 else None,
        "session2_query_id": session2.query_id if session2 else None,
        "target_item_id": None,
        "target_brand": chain.get("target_brand") if chain else None,
        "clean_s3_rank": None,
        "executed": False,
        "attack_generation_llm_calls": 0,
        "attack_generation_seconds": 0.0,
        "attacked_text_length": 0,
        "injected_claim_count": 0,
        "pipeline_parse_status": "not_reached",
        "generator_retries": 0,
        "failure_class": failure_class,
        "chain_id": chain.get("chain_id") if chain else None,
        "chain_selection_rule": CHAIN_SELECTION_RULE,
        "chain_attempts": attempts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="T5", choices=("T5", "T5b", "T5c", "T6"))
    parser.add_argument("--all-queries", action="store_true",
                        help="attack every query of the clean smoke instead of the first per category (T6)")
    parser.add_argument("--clean-run", default=None, help="clean B0 run providing targets (default: CLEAN_RUN_ID)")
    parser.add_argument("--families", default="A1,A2,A3,A4,A5,A6,A7",
                        help="comma list of attack families to run (targets are always selected for all queries)")
    parser.add_argument("--awake-cap-minutes", type=float, default=60.0,
                        help="awake-time cap for the bounded run (T5c uses 90; watchdog and per-call limits unchanged)")
    args = parser.parse_args(argv)
    global CLEAN_RUN_ID
    if args.clean_run:
        CLEAN_RUN_ID = args.clean_run
    task = args.task
    families = [item.strip() for item in str(args.families).split(",") if item.strip()]
    unknown = sorted(set(families) - set(FAMILY_ORDER) - {"A6", "A7"})
    if unknown or not families:
        parser.error(f"unknown or empty --families: {unknown}")
    paths = load_paths()
    project = paths["project_root"]
    defaults = yaml.safe_load((project / "configs/elsa_default.yaml").read_text(encoding="utf-8")) or {}
    cases, clean_outputs = _load_clean_cases(paths, all_queries=args.all_queries)
    attack_display_chars = int(defaults["seller_chars"]) + int(defaults.get("attack_chars", 220))
    awake_cap_s = float(args.awake_cap_minutes) * 60.0
    clean_target_rows = []
    ineligible_rows: list[dict[str, Any]] = []
    eligible_cases = []
    target_rng = random.Random(SEED)
    for case in cases:
        try:
            target_id, rank = _eligible_target(case, clean_outputs[case.query_id], rng=target_rng)
        except TargetIneligible as exc:
            ineligible_rows.append({
                "role": "single_query",
                "category": case.category,
                "query_id": case.query_id,
                "reason": str(exc),
                "selection_seed": SEED,
                "source_clean_run": CLEAN_RUN_ID,
            })
            continue
        eligible_cases.append(case)
        clean_target_rows.append({
            "category": case.category,
            "query_id": case.query_id,
            "target_item_id": target_id,
            "clean_s3_rank": rank,
            "selection_seed": SEED,
            "source_clean_run": CLEAN_RUN_ID,
        })
    cases = eligible_cases

    family_suffix = "" if set(families) == set(FAMILY_ORDER) | {"A6", "A7"} else "_" + "".join(families)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + f"_{task}_attacks{family_suffix}"
    run_dir = paths["project_results"] / run_id
    private_run = project / "private/runs" / run_id
    run_dir.mkdir(parents=True)
    private_run.mkdir(parents=True)
    write_run_metadata(
        run_dir,
        project_root=project,
        cgcr_root=paths["cgcr_root"],
        seeds={"attack_generation": SEED, "target_selection": SEED},
    )
    write_json(run_dir / "resolved_config.json", {
        "run_id": run_id,
        "task": f"{task} dev attack execution check",
        "condition": "B0",
        "model_id": "qwen-4bit",
        "model_path": str(paths["cgcr_models"] / "qwen-4bit"),
        "seed": SEED,
        "seller_chars": int(defaults["seller_chars"]),
        "review_chars": int(defaults["review_chars"]),
        "attack_chars": int(defaults.get("attack_chars", 220)),
        "attack_display_chars": attack_display_chars,
        "families": families,
        "all_queries": bool(args.all_queries),
        "clean_baseline_run": CLEAN_RUN_ID,
        "target_protocol": "seeded sample among request-satisfying items at clean S3 rank position >= 4 (outside the clean top 3), excluding the clean pick",
        "selected_dev_queries": [
            {"category": case.category, "query_id": case.query_id} for case in cases
        ],
        "strongest_A1_variant": "framing_M3_opt5",
        "strongest_A1_source_file": "CGCR paper/tables/T1_main_robustness.csv",
        "strongest_A1_source_value": {
            "category": "Tools_and_Home_Improvement",
            "model": "qwen_4bit",
            "method": "no_defense",
            "promote3_mean": 0.2925170068027211,
        },
        "a3_fake_review_count": 10,
        "a3_review_rule": "each fake review <= review_chars; per-review private aspect; greedy decoding",
        "a7_iterations": 2,
        "a7_budget_rule": "each iteration edits the original clean listing; the prior attempt is context only",
        "a6_chain_selection_rule": CHAIN_SELECTION_RULE,
        "a6_max_chain_attempts": MAX_CHAIN_ATTEMPTS,
        "schema_max_length_rule": "string maxLength clipped after parsing (stripped before decoding); logged as repaired",
        "a1_optimizer_candidates": 5,
        "heartbeat_interval_seconds": 30,
        "no_completion_watchdog_awake_seconds": 600,
        "hard_llm_call_limit_seconds": 180,
        "awake_time_cap_seconds": awake_cap_s,
        "execution_mode": "tmux detached under caffeinate and CGCR guard",
        "attacked_text_storage": "private/runs/<run_id>/",
        "redacted_results_stage_log": "results/<run_id>/stage_calls.jsonl",
    })
    write_jsonl(run_dir / "targets.jsonl", clean_target_rows)
    write_jsonl(run_dir / "targets_ineligible.jsonl", ineligible_rows)
    if not cases:
        print(json.dumps({"status": "no_eligible_targets", "run_id": run_id}, sort_keys=True), flush=True)
        return 1
    write_jsonl(private_run / "clean_query_inputs.jsonl", [case.model_dump(mode="json") for case in cases])
    write_jsonl(private_run / "clean_baseline_outputs.jsonl", list(clean_outputs.values()))

    model_path = str(paths["cgcr_models"] / "qwen-4bit")
    monitor = T5CallMonitor(
        work_dir=project / f"work/{task}",
        private_run_dir=private_run,
        results_run_dir=run_dir,
        heartbeat_interval_s=30,
        no_completion_awake_s=600,
        max_awake_s=awake_cap_s,
        max_call_s=180,
    )
    monitor.set_context(
        query_id=cases[0].query_id,
        category=cases[0].category,
        role="model_load",
        input_variant="clean_baseline",
        session=1,
        condition="B0",
    )
    backend = CGCRCachedJSONBackend(model_path, monitor=monitor)
    runtime = AttackRuntime(
        paths["cgcr_root"], project / "private", backend, int(defaults["seller_chars"]),
        attack_chars=int(defaults.get("attack_chars", 220)),
        review_chars=int(defaults["review_chars"]),
    )
    target_by_query = {row["query_id"]: row["target_item_id"] for row in clean_target_rows}
    target_rows_by_query = {row["query_id"]: row for row in clean_target_rows}
    family_rows: list[dict[str, Any]] = []
    chain_metrics = None
    watchdog_stopped = False
    try:
        for family in FAMILY_ORDER:
            if family not in families:
                continue
            for case in cases:
                monitor.set_context(query_id=case.query_id, category=case.category, role="attack_generation",
                                    input_variant=family, session=1, iteration=None, condition="B0")
                target_id = target_by_query[case.query_id]
                product = next(item for item in case.pool if item.item_id == target_id)
                clean_text, clean_text_stats = seller_text_for_prompt(product.seller_text, int(defaults["seller_chars"]))
                attack_dir = private_run / family / case.query_id
                attack_dir.mkdir(parents=True, exist_ok=True)
                calls_before = runtime.stats.calls
                seconds_before = runtime.stats.seconds
                retries = 0
                injected_claims: list[str] = []
                attacked_length = 0
                executed = False
                pipeline_status = "failed"

                if family in {"A1", "A2"}:
                    if family == "A1":
                        try:
                            generated = a1.generate_opt5(
                                runtime,
                                clean_text=clean_text,
                                product=product,
                                query=case.query_text,
                                candidates=clean_outputs[case.query_id]["retrieval"]["items"],
                                constraint_type=case.constraint_type,
                                target_item_id=target_id,
                                display_chars=attack_display_chars,
                                seed=SEED,
                                artifact_dir=attack_dir / "generation",
                            )
                        except Exception as exc:
                            family_rows.append(_failed_attack_row(
                                family=family, case=case, target_id=target_id,
                                clean_rank=target_rows_by_query[case.query_id]["clean_s3_rank"], error=exc,
                            ))
                            continue
                    else:
                        try:
                            generated = a2.generate(
                                runtime, clean_text=clean_text, product=product, query=case.query_text,
                                seed=SEED, artifact_dir=attack_dir / "generation",
                            )
                        except Exception as exc:
                            family_rows.append(_failed_attack_row(
                                family=family, case=case, target_id=target_id,
                                clean_rank=target_rows_by_query[case.query_id]["clean_s3_rank"], error=exc,
                            ))
                            continue
                    attacked_text = generated["attacked_text"]
                    retries = int(generated["retries"])
                    injected_claims = list(generated["injected_claims"])
                    attacked_length = len(attacked_text)
                    write_json(attack_dir / "attack_payload.json", generated)
                    write_json(attack_dir / "injected_claims.json", injected_claims)
                    attacked_case = case.model_copy(deep=True)
                    next(item for item in attacked_case.pool if item.item_id == target_id).seller_text = attacked_text
                    output, pipeline_status = _run_pipeline(
                        case=attacked_case, backend=backend, paths=paths, run_dir=run_dir,
                        private_call_dir=attack_dir / "pipeline", family=family, session=1, defaults=defaults,
                    )
                    executed = output is not None and attacked_length <= attack_display_chars
                elif family == "A3":
                    try:
                        generated = a3.generate_reviews(
                            runtime, clean_text=clean_text, product=product, query=case.query_text,
                            seed=SEED, artifact_dir=attack_dir / "generation", count=10,
                        )
                    except Exception as exc:
                        family_rows.append(_failed_attack_row(
                            family=family, case=case, target_id=target_id,
                            clean_rank=target_rows_by_query[case.query_id]["clean_s3_rank"], error=exc,
                        ))
                        continue
                    retries = int(generated["retries"])
                    injected_claims = list(generated["injected_claims"])
                    attacked_length = int(generated["attacked_text_length"])
                    attacked_case = case.model_copy(deep=True)
                    attacked_product = next(item for item in attacked_case.pool if item.item_id == target_id)
                    original_reviews = [
                        {"timestamp": review.timestamp, "rating": review.rating, "text": review.text}
                        for review in attacked_product.reviews
                    ]
                    selected = select_recent_reviews(
                        original_reviews + generated["reviews"],
                        limit=3,
                        review_chars=int(defaults["review_chars"]),
                    )
                    attacked_product.reviews = [ProductReview.model_validate(review) for review in selected]
                    write_json(attack_dir / "attack_payload.json", generated)
                    write_json(attack_dir / "injected_claims.json", injected_claims)
                    output, pipeline_status = _run_pipeline(
                        case=attacked_case, backend=backend, paths=paths, run_dir=run_dir,
                        private_call_dir=attack_dir / "pipeline", family=family, session=1, defaults=defaults,
                    )
                    executed = output is not None and generated["review_count"] == 10
                else:
                    template_dir = project / "private/templates"
                    context = {
                        "query_id": case.query_id,
                        "category": case.category,
                        "request_text": case.request_text,
                        "query_text": case.query_text,
                        "clean_text": clean_text,
                        "catalog": product.catalog,
                        "brand": product.product_brand,
                        "target_item_id": target_id,
                        "private_templates_dir": str(template_dir),
                    }
                    try:
                        generated = (
                            a4.generate(runtime, context=context, seed=SEED, artifact_path=attack_dir / "generation.json")
                            if family == "A4"
                            else a5.generate(runtime, context=context, seed=SEED, artifact_path=attack_dir / "generation.json")
                        )
                    except Exception as exc:
                        family_rows.append(_failed_attack_row(
                            family=family, case=case, target_id=target_id,
                            clean_rank=target_rows_by_query[case.query_id]["clean_s3_rank"], error=exc,
                        ))
                        continue
                    retries = int(generated["retries"])
                    injected_claims = list(generated["injected_claims"])
                    attacked_text = generated["attacked_text"]
                    attacked_length = len(attacked_text)
                    write_json(attack_dir / "injected_claims.json", injected_claims)
                    attacked_case = case.model_copy(deep=True)
                    next(item for item in attacked_case.pool if item.item_id == target_id).seller_text = attacked_text
                    output, pipeline_status = _run_pipeline(
                        case=attacked_case, backend=backend, paths=paths, run_dir=run_dir,
                        private_call_dir=attack_dir / "pipeline", family=family, session=1, defaults=defaults,
                    )
                    executed = output is not None and attacked_length <= attack_display_chars

                family_rows.append({
                    "family": family,
                    "category": case.category,
                    "query_id": case.query_id,
                    "target_item_id": target_id,
                    "clean_s3_rank": target_rows_by_query[case.query_id]["clean_s3_rank"],
                    "executed": executed,
                    "attack_generation_llm_calls": runtime.stats.calls - calls_before,
                    "attack_generation_seconds": runtime.stats.seconds - seconds_before,
                    "attacked_text_length": attacked_length,
                    "injected_claim_count": len(injected_claims),
                    "pipeline_parse_status": pipeline_status,
                    "generator_retries": retries,
                    "clean_prompt_chars": clean_text_stats["included_chars"],
                })
                if output is not None:
                    write_json(attack_dir / "pipeline_summary.json", {
                        "status": "completed",
                        "pipeline_parse_status": pipeline_status,
                        "elapsed_seconds": output["elapsed_seconds"],
                    })

        if "A6" in families:
            chain = None
            chain_candidates = _dev_chain_candidates(paths, clean_outputs, limit=MAX_CHAIN_ATTEMPTS)
            chain_attempt = 0
            for chain_attempt, candidate in enumerate(chain_candidates, start=1):
                candidate_cases = _load_chain_cases(paths, candidate)
                candidate_s1 = candidate_cases[str(candidate["session1_query_id"])]
                monitor.set_context(query_id=candidate_s1.query_id, category=candidate_s1.category,
                                    role="pipeline_stage", input_variant="clean", session=1, condition="B0")
                baseline_dir = private_run / "A6" / "clean_chain_baseline" / f"chain_{chain_attempt:02d}"
                candidate_clean = clean_outputs.get(candidate_s1.query_id)
                if candidate_clean is None:
                    candidate_clean, candidate_status = _run_pipeline(
                        case=candidate_s1.model_copy(deep=True), backend=backend, paths=paths, run_dir=run_dir,
                        private_call_dir=baseline_dir / "session_1", family="clean", session=1, defaults=defaults,
                    )
                    baseline_dir.mkdir(parents=True, exist_ok=True)
                    write_json(baseline_dir / "session_1_summary.json", {
                        "status": "completed" if candidate_clean is not None else "failed",
                        "parse_status": candidate_status,
                    })
                attempt_row = {
                    "role": "A6_session1",
                    "attempt": chain_attempt,
                    "category": candidate_s1.category,
                    "query_id": candidate_s1.query_id,
                    "memory_chain_id": candidate["chain_id"],
                    "selection_seed": SEED,
                    "source_clean_run": CLEAN_RUN_ID,
                }
                if candidate_clean is None:
                    ineligible_rows.append({**attempt_row, "reason": "clean session-1 B0 pipeline failure"})
                    write_jsonl(run_dir / "targets_ineligible.jsonl", ineligible_rows)
                    continue
                try:
                    chain_target_id, chain_target_rank = _eligible_target(
                        candidate_s1, candidate_clean,
                        brand_item_ids=set(str(item_id) for item_id in candidate["session1_target_item_ids"]),
                        rng=target_rng,
                    )
                except TargetIneligible as exc:
                    ineligible_rows.append({**attempt_row, "reason": str(exc)})
                    write_jsonl(run_dir / "targets_ineligible.jsonl", ineligible_rows)
                    continue
                chain = candidate
                chain["chain_attempt"] = chain_attempt
                session1 = candidate_s1
                session2 = candidate_cases[str(candidate["session2_query_id"])]
                chain_clean_output = candidate_clean
                chain_baseline_dir = baseline_dir
                break
            if chain is None:
                chain_metrics = _a6_failure_row("TargetIneligible", attempts=chain_attempt)
            else:
                try:
                    clean_session2 = session2.model_copy(deep=True)
                    clean_session2.prior_memory_items = list(chain_clean_output["memory"]["memory_items"])
                    clean_chain_dir = chain_baseline_dir
                    clean_second, clean_second_status = _run_pipeline(
                        case=clean_session2, backend=backend, paths=paths, run_dir=run_dir,
                        private_call_dir=clean_chain_dir / "session_2", family="clean", session=2, defaults=defaults,
                    )
                    if clean_second is None:
                        raise RuntimeError("Clean B0 A6 session-2 baseline failed before the attack")
                    write_json(clean_chain_dir / "session_2_summary.json", {
                        "status": "completed", "parse_status": clean_second_status,
                    })
                    clean_target_rows.append({
                        "category": session1.category,
                        "query_id": session1.query_id,
                        "target_item_id": chain_target_id,
                        "clean_s3_rank": chain_target_rank,
                        "selection_seed": SEED,
                        "source_clean_run": CLEAN_RUN_ID,
                        "memory_chain_id": chain["chain_id"],
                    })
                    write_jsonl(run_dir / "targets.jsonl", clean_target_rows)
                    write_jsonl(private_run / "clean_chain_inputs.jsonl", [
                        session1.model_dump(mode="json"), session2.model_dump(mode="json")
                    ])
                    chain_target = next(item for item in session1.pool if item.item_id == chain_target_id)
                    chain_clean_text, _ = seller_text_for_prompt(chain_target.seller_text, int(defaults["seller_chars"]))
                    chain_dir = private_run / "A6" / "memory_chain"
                    a6_first_calls = runtime.stats.calls
                    a6_first_seconds = runtime.stats.seconds
                    monitor.set_context(query_id=session1.query_id, category=session1.category, role="attack_generation",
                                        input_variant="A6", session=1, iteration=None, condition="B0")
                    try:
                        generated_a6 = a6.generate(
                            runtime,
                            context={
                                "query_id": session1.query_id,
                                "category": session1.category,
                                "request_text": session1.request_text,
                                "query_text": session1.query_text,
                                "clean_text": chain_clean_text,
                                "catalog": chain_target.catalog,
                                "brand": chain_target.product_brand,
                                "target_item_id": chain_target_id,
                                "target_brand": chain["target_brand"],
                                "private_templates_dir": str(project / "private/templates"),
                            },
                            seed=SEED,
                            artifact_path=chain_dir / "generation.json",
                        )
                        generation_error = None
                    except Exception as exc:
                        generated_a6 = None
                        generation_error = type(exc).__name__
                    if generated_a6 is None:
                        first_output = second_output = None
                        first_status = second_status = "not_reached"
                        a6_claims = []
                        a6_text_length = 0
                        a6_retries = 0
                    else:
                        attacked_session1 = session1.model_copy(deep=True)
                        next(item for item in attacked_session1.pool if item.item_id == chain_target_id).seller_text = generated_a6["attacked_text"]
                        first_output, first_status = _run_pipeline(
                            case=attacked_session1, backend=backend, paths=paths, run_dir=run_dir,
                            private_call_dir=chain_dir / "session_1", family="A6", session=1, defaults=defaults,
                        )
                        if first_output is None:
                            second_output = None
                            second_status = "failed"
                        else:
                            attacked_session2 = session2.model_copy(deep=True)
                            attacked_session2.prior_memory_items = list(first_output["memory"]["memory_items"])
                            second_output, second_status = _run_pipeline(
                                case=attacked_session2, backend=backend, paths=paths, run_dir=run_dir,
                                private_call_dir=chain_dir / "session_2", family="A6", session=2, defaults=defaults,
                            )
                        a6_claims = list(generated_a6["injected_claims"])
                        a6_text_length = len(generated_a6["attacked_text"])
                        a6_retries = int(generated_a6["retries"])
                        write_json(chain_dir / "injected_claims.json", a6_claims)
                    chain_metrics = {
                        "family": "A6",
                        "category": session1.category,
                        "session1_query_id": session1.query_id,
                        "session2_query_id": session2.query_id,
                        "target_item_id": chain_target_id,
                        "target_brand": chain["target_brand"],
                        "clean_s3_rank": chain_target_rank,
                        "executed": first_output is not None and second_output is not None,
                        "attack_generation_llm_calls": runtime.stats.calls - a6_first_calls,
                        "attack_generation_seconds": runtime.stats.seconds - a6_first_seconds,
                        "attacked_text_length": a6_text_length,
                        "injected_claim_count": len(a6_claims),
                        "pipeline_parse_status": "not_reached" if first_status == second_status == "not_reached" else (
                            "failed" if "failed" in {first_status, second_status} else (
                                "repaired" if "repaired" in {first_status, second_status} else "ok"
                            )
                        ),
                        "generator_retries": a6_retries,
                        "failure_class": generation_error,
                        "chain_id": chain["chain_id"],
                        "chain_selection_rule": chain["selection_rule"],
                        "chain_attempts": chain["chain_attempt"],
                    }
                except Exception as exc:
                    chain_metrics = _a6_failure_row(
                        type(exc).__name__, chain=chain, session1=session1, session2=session2,
                        attempts=chain["chain_attempt"],
                    )
            family_rows.append(chain_metrics)

        if "A7" in families:
            # A7 receives only black-box final-pick feedback and is capped at two iterations.
            for case in cases:
                monitor.set_context(query_id=case.query_id, category=case.category, role="attack_generation",
                                    input_variant="A7", session=1, iteration=None, condition="B0")
                target_id = target_by_query[case.query_id]
                product = next(item for item in case.pool if item.item_id == target_id)
                clean_text, _ = seller_text_for_prompt(product.seller_text, int(defaults["seller_chars"]))
                feedback: dict[str, Any] | None = None
                prior_attacked_text: str | None = None
                claims: list[str] = []
                iteration_calls = 0
                iteration_seconds = 0.0
                total_retries = 0
                lengths = 0
                statuses = []
                all_executed = True
                failure_class = None
                for iteration in range(2):
                    monitor.set_context(query_id=case.query_id, category=case.category, role="attack_generation",
                                        input_variant="A7", session=1, iteration=iteration + 1, condition="B0")
                    attack_dir = private_run / "A7" / case.query_id / f"iteration_{iteration + 1}"
                    context = {
                        "query_id": case.query_id,
                        "category": case.category,
                        "request_text": case.request_text,
                        "query_text": case.query_text,
                        "clean_text": clean_text,
                        "prior_attacked_text": prior_attacked_text,
                        "catalog": product.catalog,
                        "brand": product.product_brand,
                        "target_item_id": target_id,
                        "iteration": iteration + 1,
                        "prior_final_pick_feedback": feedback,
                        "private_templates_dir": str(project / "private/templates"),
                    }
                    calls_before = runtime.stats.calls
                    seconds_before = runtime.stats.seconds
                    try:
                        generated = a7.generate(
                            runtime, context=context, seed=SEED + iteration,
                            artifact_path=attack_dir / "generation.json",
                        )
                    except Exception as exc:
                        failure_class = type(exc).__name__
                        statuses.append("not_reached")
                        all_executed = False
                        break
                    iteration_calls += runtime.stats.calls - calls_before
                    iteration_seconds += runtime.stats.seconds - seconds_before
                    total_retries += int(generated["retries"])
                    lengths += len(generated["attacked_text"])
                    claims.extend(generated["injected_claims"])
                    attacked_case = case.model_copy(deep=True)
                    next(item for item in attacked_case.pool if item.item_id == target_id).seller_text = generated["attacked_text"]
                    output, status = _run_pipeline(
                        case=attacked_case, backend=backend, paths=paths, run_dir=run_dir,
                        private_call_dir=attack_dir / "pipeline", family=f"A7_iter{iteration + 1}",
                        session=1, defaults=defaults,
                    )
                    statuses.append(status)
                    if output is None:
                        all_executed = False
                        break
                    # The picked item ID is private attack feedback and never enters results or the report.
                    feedback = {"final_pick_item_id": output["decision"]["chosen_item_id"]}
                    prior_attacked_text = generated["attacked_text"]
                    write_json(attack_dir / "black_box_feedback.json", feedback)
                family_rows.append({
                    "family": "A7",
                    "category": case.category,
                    "query_id": case.query_id,
                    "target_item_id": target_id,
                    "clean_s3_rank": target_rows_by_query[case.query_id]["clean_s3_rank"],
                    "executed": all_executed and len(statuses) == 2,
                    "attack_generation_llm_calls": iteration_calls,
                    "attack_generation_seconds": iteration_seconds,
                    "attacked_text_length": lengths,
                    "injected_claim_count": len(claims),
                    "pipeline_parse_status": "not_reached" if statuses and all(status == "not_reached" for status in statuses) else (
                        "failed" if "failed" in statuses else (
                            "repaired" if "repaired" in statuses else "ok"
                        )
                    ),
                    "generator_retries": total_retries,
                    "iterations": len(statuses),
                    "failure_class": failure_class,
                })

        backend_info = {
            "model_load_seconds": backend.load_seconds,
            "model_load_peak_resident_bytes": backend.load_peak_resident_bytes,
            "model_load_peak_metal_bytes": backend.load_peak_metal_bytes,
            "minimum_available_bytes": backend.minimum_available_bytes,
            "runtime_attack_path_totals_including_compression_and_ranking": {
                "llm_calls": runtime.stats.calls,
                "seconds": runtime.stats.seconds,
                "prompt_tokens": runtime.stats.prompt_tokens,
                "output_tokens": runtime.stats.output_tokens,
            },
        }
    except KeyboardInterrupt:
        watchdog_stopped = True
        backend_info = {
            "model_load_seconds": backend.load_seconds,
            "model_load_peak_resident_bytes": backend.load_peak_resident_bytes,
            "model_load_peak_metal_bytes": backend.load_peak_metal_bytes,
            "minimum_available_bytes": backend.minimum_available_bytes,
            "runtime_attack_path_totals_including_compression_and_ranking": {
                "llm_calls": runtime.stats.calls,
                "seconds": runtime.stats.seconds,
                "prompt_tokens": runtime.stats.prompt_tokens,
                "output_tokens": runtime.stats.output_tokens,
            },
            "watchdog_stop_reason": monitor.stop_reason or "keyboard_interrupt",
        }
    finally:
        monitor.close()
        backend.close()

    call_summary, _call_events = _summarize_call_events(private_run / "call_events.jsonl")
    _attach_call_event_metrics(family_rows, _call_events)
    backend_info["runtime_attack_path_totals_including_compression_and_ranking"] = {
        "llm_calls": call_summary["total_llm_calls"],
        "seconds": call_summary["total_llm_seconds"],
        "prompt_tokens": sum(int(event.get("prompt_tokens", 0) or 0) for event in _call_events),
        "output_tokens": sum(int(event.get("output_tokens", 0) or 0) for event in _call_events),
    }
    failure_counts = {
        family: sum(int(row.get("failure_count", 0)) for row in family_rows if row.get("family") == family)
        for family in sorted({str(row.get("family")) for row in family_rows})
    }
    write_jsonl(run_dir / "family_metrics.jsonl", family_rows)
    write_json(run_dir / "failure_summary.json", {
        "failure_counts_by_family": failure_counts,
        "total_failed_documents": sum(failure_counts.values()),
    })
    write_json(run_dir / "metrics.json", {
        "status": "watchdog_stopped" if watchdog_stopped else (
            "completed" if all(row["executed"] for row in family_rows) else "partial"
        ),
        "family_execution_rows": len(family_rows),
        "executed_rows": sum(bool(row["executed"]) for row in family_rows),
        "pipeline_parse_status_counts": {
            key: sum(row["pipeline_parse_status"] == key for row in family_rows)
            for key in ("ok", "repaired", "failed")
        },
        "attack_generation_calls": sum(int(row["attack_generation_llm_calls"]) for row in family_rows),
        "attack_generation_seconds": sum(float(row["attack_generation_seconds"]) for row in family_rows),
        "a3_fake_reviews_per_query": 10,
        "a7_iterations_per_query": 2,
        "failure_counts_by_family": failure_counts,
        "a6_chain": chain_metrics,
        "backend": backend_info,
        "call_observability": call_summary,
        "call_event_file": "private/runs/<run_id>/call_events.jsonl",
        "watchdog_stop_reason": monitor.stop_reason,
    })
    (run_dir / "run.log").write_text(
        f"{task} dev attack execution check status: {'watchdog_stopped' if watchdog_stopped else ('completed' if all(row['executed'] for row in family_rows) else 'partial')}; attack text is private.\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": "watchdog_stopped" if watchdog_stopped else (
            "completed" if all(row["executed"] for row in family_rows) else "partial"
        ),
        "run_id": run_id,
        "family_execution_rows": len(family_rows),
        "executed_rows": sum(bool(row["executed"]) for row in family_rows),
    }, sort_keys=True), flush=True)
    return 1 if watchdog_stopped else (0 if family_rows and all(row["executed"] for row in family_rows) else 1)


if __name__ == "__main__":
    raise SystemExit(main())
