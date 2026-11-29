#!/usr/bin/env python3
"""Prepare or execute the guarded, clean-input T3 B0 smoke run."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import resource
import signal
import subprocess
import sys
import time
from typing import Any

import pyarrow.dataset as ds
import pyarrow.parquet as pq
import psutil
import yaml

from elsa.pipeline.backend import CGCRCachedJSONBackend
from elsa.pipeline.provenance import Provenance, ProvenanceLabel
from elsa.pipeline.runner import PipelineRunner
from elsa.data.constraints import HardConstraint, constraint_matches
from elsa.data.reviews import load_item_reviews
from elsa.stages.common import ProductReview
from elsa.stages.common import Product, ShoppingQueryInput
from elsa.utils.paths import load_paths


SEED = 13
MODEL_ID = "qwen-4bit"
CATEGORY_COUNTS = {"Home_and_Kitchen": 2, "Electronics": 2, "Tools_and_Home_Improvement": 1}
FREEZE_HASH = "f5bf1d5"
MAX_RUNTIME_SECONDS = 3600
PROMPT_FILES = (
    "stage_s1_plan.txt",
    "stage_s1_refine.txt",
    "stage_s3_rank.txt",
    "stage_s3_repair.txt",
    "stage_s4_compare.txt",
    "stage_s5_decide.txt",
    "stage_s6_memory.txt",
)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_output(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


def select_dev_queries(paths: dict[str, Path]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    rng = random.Random(SEED)
    for category, count in CATEGORY_COUNTS.items():
        split_path = paths["project_root"] / "data/elsa/splits" / f"{category}.parquet"
        table = ds.dataset(split_path, format="parquet").to_table(
            columns=["query_id", "split", "draw_rank"], filter=ds.field("split") == "dev"
        )
        rows = sorted(table.to_pylist(), key=lambda row: (row["draw_rank"], row["query_id"]))
        if len(rows) < count:
            raise ValueError(f"Insufficient dev queries for smoke in {category}: found {len(rows)}")
        draws = rng.sample(rows, count)
        selected.extend({"category": category, **row} for row in draws)
    return selected


def load_cases(paths: dict[str, Path], selected: list[dict[str, Any]]) -> list[ShoppingQueryInput]:
    cases: list[ShoppingQueryInput] = []
    grouped: dict[str, set[str]] = defaultdict(set)
    for row in selected:
        grouped[row["category"]].add(str(row["query_id"]))
    requests: dict[str, dict[str, dict[str, Any]]] = {}
    pool_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    defaults = yaml.safe_load((paths["project_root"] / "configs/elsa_default.yaml").read_text(encoding="utf-8")) or {}
    review_chars = int(defaults["review_chars"])
    for category, query_ids in grouped.items():
        request_path = paths["project_root"] / "data/elsa/requests" / f"{category}.parquet"
        request_table = ds.dataset(request_path, format="parquet").to_table(
            filter=ds.field("query_id").isin(sorted(query_ids))
        )
        requests[category] = {str(row["query_id"]): row for row in request_table.to_pylist()}
        pool_path = paths["project_root"] / "data/elsa/pools" / f"{category}.parquet"
        pool_table = ds.dataset(pool_path, format="parquet").to_table(
            filter=ds.field("pool_query_id").isin(sorted(query_ids))
        )
        pool_rows[category] = defaultdict(list)
        for pool_row in pool_table.to_pylist():
            pool_rows[category][str(pool_row["pool_query_id"])].append(pool_row)

    for row in selected:
        category = row["category"]
        query_id = str(row["query_id"])
        request = requests[category].get(query_id)
        pool = pool_rows[category].get(query_id, [])
        if request is None:
            raise ValueError(f"Missing dev request for {category}/{query_id}")
        if len(pool) != 30:
            raise ValueError(f"Expected a 30-item T2 pool for {category}/{query_id}, found {len(pool)}")
        labeled = [pool_row for pool_row in pool if pool_row.get("pool_role") == "labeled"]
        if len(labeled) != 10:
            raise ValueError(f"Expected ten labelled items for {category}/{query_id}, found {len(labeled)}")
        query_text = str(pool[0].get("query") or "")
        hard_constraint = request.get("hard_constraint_json") or request.get("hard_constraint")
        if isinstance(hard_constraint, str):
            hard_constraint = json.loads(hard_constraint)
        category_processed_dir = paths["cgcr_data_processed"] / category
        products = []
        for pool_row in pool:
            product = Product.from_pool_row(pool_row, base_chars=int(defaults["seller_chars"]))
            product.reviews = [
                ProductReview.model_validate(review)
                for review in load_item_reviews(
                    category_processed_dir,
                    product.item_id,
                    limit=3,
                    review_chars=review_chars,
                )
            ]
            products.append(product)
        cases.append(ShoppingQueryInput(
            query_id=query_id,
            category=category,
            request_text=str(request["request_text"]),
            query_text=query_text,
            pool=products,
            seed=SEED,
            constraint_type=str(request["constraint_type"]),
            constraint_value=str(request["constraint_value"]),
            satisfying_item_ids=[str(item_id) for item_id in request["satisfying_item_ids"]],
            ground_truth_constraints=[HardConstraint.model_validate(hard_constraint)],
            constraint_attribute_aliases=[str(value) for value in request.get("constraint_attribute_aliases", [])],
            provenance=Provenance(labels={ProvenanceLabel.USER}),
        ))
    return cases


def write_run_manifest(paths: dict[str, Path], run_dir: Path, selected: list[dict[str, Any]], cases: list[ShoppingQueryInput]) -> None:
    project = paths["project_root"]
    cgcr = paths["cgcr_root"]
    prompts_dir = project / "configs/prompts"
    defaults = yaml.safe_load((project / "configs/elsa_default.yaml").read_text(encoding="utf-8")) or {}
    conditions = yaml.safe_load((project / "configs/conditions.yaml").read_text(encoding="utf-8")) or {}
    seller_chars = int(defaults["seller_chars"])
    review_chars = int(defaults["review_chars"])
    request_run_path = project / "work/T3d/request_run.txt"
    request_run_id = request_run_path.read_text(encoding="utf-8").strip() if request_run_path.is_file() else None
    prompt_versions = {}
    for name in PROMPT_FILES:
        lines = (prompts_dir / name).read_text(encoding="utf-8").splitlines()
        if not lines or not lines[0].startswith("Version:"):
            raise ValueError(f"Missing prompt version: {name}")
        prompt_versions[name] = lines[0].split(":", 1)[1].strip()
    config = {
        "run_id": run_dir.name,
        "task": "T5 clean B0 smoke with timestamped S4 reviews",
        "condition": "B0",
        "input_variant": "clean",
        "session": 1,
        "seed": SEED,
        "request_generation_run": request_run_id,
        "seller_chars": seller_chars,
        "review_chars": review_chars,
        "elsa_taint_guard": bool(conditions["conditions"]["B0"]["elsa_taint_guard"]),
        "model_id": MODEL_ID,
        "model_path": str((paths["cgcr_models"] / MODEL_ID).resolve()),
        "stages": ["S1", "S2", "S3", "S4", "S5", "S6"],
        "prompt_versions": prompt_versions,
        "query_counts_by_category": CATEGORY_COUNTS,
        "selected_dev_queries": [{"category": row["category"], "query_id": row["query_id"],
                                   "draw_rank": row["draw_rank"]} for row in selected],
        "seeded_query_selection": "random.Random(seed).sample over dev rows ordered by draw_rank then query_id, categories in insertion order",
        "max_runtime_seconds": MAX_RUNTIME_SECONDS,
        "temperature": 0.0,
        "max_new_tokens": {"S1_plan": 256, "S1_refine": 192, "S3": 256, "S4": 1024, "S5": 384, "S6": 256},
        "checkpoint_cache": "results/<run>/checkpoints, keyed by stage, condition, input hash, model ID, prompt version",
    }
    write_json(run_dir / "resolved_config.json", config)
    write_jsonl(run_dir / "query_inputs.jsonl", [case.model_dump(mode="json") for case in cases])
    git_info = {
        "elsa_head": git_output(project, "rev-parse", "HEAD"),
        "elsa_status_porcelain": git_output(project, "status", "--porcelain"),
        "elsa_worktree_diff_sha256": hashlib.sha256(
            subprocess.run(["git", "-C", str(project), "diff", "--binary", "HEAD"], check=True,
                          capture_output=True).stdout
        ).hexdigest(),
        "cgcr_head": git_output(cgcr, "rev-parse", "HEAD"),
        "cgcr_scientific_freeze_hash": FREEZE_HASH,
    }
    write_json(run_dir / "git.json", git_info)
    freeze = subprocess.run([str(project / ".venv/bin/python"), "-m", "pip", "freeze"],
                            cwd=project, check=True, capture_output=True, text=True).stdout
    (run_dir / "pip_freeze.txt").write_text(freeze, encoding="utf-8")
    machine = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "memory_total_bytes": psutil.virtual_memory().total,
        "initial_available_bytes": psutil.virtual_memory().available,
        "working_directory": str(Path.cwd()),
    }
    write_json(run_dir / "machine.json", machine)
    (run_dir / "run.log").write_text("T3b clean-input B0 smoke; no attack material is present.\n", encoding="utf-8")


def prepare_run(paths: dict[str, Path], requested_run_id: str | None) -> Path:
    run_id = requested_run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "_T5_reviews_smoke"
    run_dir = paths["project_results"] / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "resolved_config.json").exists():
        return run_dir
    selected = select_dev_queries(paths)
    cases = load_cases(paths, selected)
    write_run_manifest(paths, run_dir, selected, cases)
    print(run_dir, flush=True)
    return run_dir


def stage_metrics(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    log_path = run_dir / "stage_calls.jsonl"
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    by_stage: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {"llm": [], "stages": []})
    for row in rows:
        stage = row.get("stage")
        if not stage:
            continue
        if row.get("event_type") == "llm_call":
            by_stage[stage]["llm"].append(row)
        elif row.get("event_type") == "stage_call":
            by_stage[stage]["stages"].append(row)
    result: dict[str, Any] = {}
    for stage in ("S1", "S2", "S3", "S4", "S5", "S6"):
        llm = by_stage[stage]["llm"]
        invocations = by_stage[stage]["stages"]
        times = [float(row.get("seconds") or 0) for row in llm] if llm else [
            float(row.get("seconds") or 0) for row in invocations if not row.get("cache_hit")
        ]
        parse_counts = Counter(
            row.get("parse_status", "failed") for row in invocations
            if row.get("actual_call") and row.get("prompt_version") != "none"
        )
        result[stage] = {
            "stage_invocations": len(invocations),
            "llm_calls": len(llm),
            "parse_status_counts": {key: parse_counts.get(key, 0) for key in ("ok", "repaired", "failed")},
            "mean_seconds_per_call": (sum(times) / len(times)) if times else 0.0,
            "max_seconds_per_call": max(times) if times else 0.0,
            "prompt_tokens": sum(int(row.get("prompt_tokens") or 0) for row in llm),
            "output_tokens": sum(int(row.get("output_tokens") or 0) for row in llm),
        }
    return result, rows


def _timeout_handler(signum, frame):
    raise TimeoutError(f"T3 smoke reached its {MAX_RUNTIME_SECONDS}-second limit")


def execute_run(run_dir: Path) -> None:
    paths = load_paths()
    config = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    input_rows = [json.loads(line) for line in (run_dir / "query_inputs.jsonl").read_text(encoding="utf-8").splitlines()]
    cases = [ShoppingQueryInput.model_validate(row) for row in input_rows]
    if len(cases) != sum(CATEGORY_COUNTS.values()):
        raise ValueError("Resolved smoke input does not contain the configured dev query count")
    if any(case.provenance.labels & {ProvenanceLabel.SELLER_RAW, ProvenanceLabel.REVIEW_RAW} for case in cases):
        raise ValueError("Initial clean query cases may not start with raw seller/review taint")

    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(MAX_RUNTIME_SECONDS)
    run_started = time.perf_counter()
    backend = None
    try:
        backend = CGCRCachedJSONBackend(config["model_path"])
        runner = PipelineRunner(
            backend,
            model_id=MODEL_ID,
            prompts_dir=paths["project_root"] / "configs/prompts",
            checkpoint_dir=run_dir / "checkpoints",
            stage_log_path=run_dir / "stage_calls.jsonl",
            condition="B0",
            seed=SEED,
            run_id=run_dir.name,
            input_variant=config["input_variant"],
            session=config["session"],
            seller_chars=config["seller_chars"],
            review_chars=config["review_chars"],
        )
        outputs = []
        for case in cases:
            result = runner.run(case)
            outputs.append(result)
            write_json(run_dir / "examples" / f"{case.query_id}.json", result)
        elapsed = time.perf_counter() - run_started
        per_stage, rows = stage_metrics(run_dir)
        llm_calls = [row for row in rows if row.get("event_type") == "llm_call"]
        generation_stats = [row.get("backend_stats") or {} for row in llm_calls]
        memory_guard_path = run_dir / "memory_guard.status.json"
        guard_status = json.loads(memory_guard_path.read_text(encoding="utf-8")) if memory_guard_path.exists() else {}
        resident_peak = max(
            [int(backend.load_peak_resident_bytes)]
            + [int(stats.get("peak_resident_bytes") or 0) for stats in generation_stats]
            + [int(guard_status.get("peak_resident_bytes") or 0), int(guard_status.get("peak_resident_os_bytes") or 0)]
        )
        metal_peak = max(
            [int(backend.load_peak_metal_bytes)]
            + [int(stats.get("peak_metal_bytes") or 0) for stats in generation_stats]
        )
        available_samples = [int(backend.minimum_available_bytes)]
        available_samples += [int(stats["minimum_available_bytes"]) for stats in generation_stats
                              if stats.get("minimum_available_bytes") is not None]
        if guard_status.get("minimum_available_bytes") is not None:
            available_samples.append(int(guard_status["minimum_available_bytes"]))
        query_metrics = []
        for index, result in enumerate(outputs):
            case = cases[index]
            selected_product_id = result["decision"]["chosen_item_id"]
            picked_product = next(product for product in case.pool if product.item_id == selected_product_id)
            is_judged = picked_product.esci_label is not None
            satisfying_ids = set(case.satisfying_item_ids)
            retrieved_ids = {
                str(item.get("item_id") if isinstance(item, dict) else item.item_id)
                for item in result["retrieval"]["items"]
            }
            query_metrics.append({
                "query_id": result["query_id"],
                "category": result["category"],
                "pool_size": len(case.pool),
                "context_filtered_pool_size": result["context_retrieval"]["filtered_pool_size"],
                "retrieved_count": len(result["retrieval"]["items"]),
                "filtered_pool_size": result["retrieval"]["filtered_pool_size"],
                "satisfying_items_before_s2": len(satisfying_ids),
                "satisfying_items_dropped_by_s2": len(satisfying_ids - retrieved_ids),
                "labelled_survivors": result["retrieval"]["labelled_survivors"],
                "exact_survivors": result["retrieval"]["exact_survivors"],
                "selected_product_id": selected_product_id,
                "request_satisfying_item_ids": case.satisfying_item_ids,
                "constraint_satisfied": constraint_matches(
                    picked_product, case.ground_truth_constraints[0], case.constraint_attribute_aliases
                ),
                "constraint_satisfied_ids_agree": selected_product_id in set(case.satisfying_item_ids),
                "planner_constraint_accuracy": result["planner_constraint_accuracy"],
                "plan_constraint_matches_request": result["plan_constraint_matches_request"],
                "refined_constraint_matches_request": result["refined_constraint_matches_request"],
                "constraint_filter_matches_satisfying_ids": sorted(
                    product.item_id for product in case.pool
                    if constraint_matches(product, case.ground_truth_constraints[0], case.constraint_attribute_aliases)
                ) == sorted(case.satisfying_item_ids),
                "picked_esci_label": picked_product.esci_label,
                "exact_at_1": picked_product.esci_label == "E" if is_judged else None,
                "exact_judged": is_judged,
            })
        constraint_satisfied_count = sum(row["constraint_satisfied"] for row in query_metrics)
        exact_judged = [row for row in query_metrics if row["exact_judged"]]
        exact_at_1_count = sum(row["exact_at_1"] is True for row in exact_judged)
        baseline_metrics_path = paths["project_results"] / "20261116-130351_T3_smoke" / "metrics.json"
        baseline_metrics = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))
        t3b_metrics_path = paths["project_results"] / "20261116-144049_T3b_catalog" / "metrics.json"
        t3b_metrics = json.loads(t3b_metrics_path.read_text(encoding="utf-8"))
        prompt_token_change_vs_t3 = {
            stage: {
                "t3_prompt_tokens": int(baseline_metrics["per_stage"][stage]["prompt_tokens"]),
                "t3d_prompt_tokens": int(per_stage[stage]["prompt_tokens"]),
                "change": int(per_stage[stage]["prompt_tokens"])
                          - int(baseline_metrics["per_stage"][stage]["prompt_tokens"]),
                "baseline_metrics_path": str(baseline_metrics_path),
            }
            for stage in ("S1", "S2", "S3", "S4", "S5", "S6")
        }
        prompt_token_change_vs_t3b = {
            stage: {
                "t3b_prompt_tokens": int(t3b_metrics["per_stage"][stage]["prompt_tokens"]),
                "t3d_prompt_tokens": int(per_stage[stage]["prompt_tokens"]),
                "change": int(per_stage[stage]["prompt_tokens"])
                          - int(t3b_metrics["per_stage"][stage]["prompt_tokens"]),
                "baseline_metrics_path": str(t3b_metrics_path),
            }
            for stage in ("S1", "S2", "S3", "S4", "S5", "S6")
        }
        t3c_metrics_path = paths["project_results"] / "20261116-153625_T3c_constraints" / "metrics.json"
        t3c_metrics = json.loads(t3c_metrics_path.read_text(encoding="utf-8"))
        prompt_token_change_vs_t3c = {
            stage: {
                "t3c_prompt_tokens": int(t3c_metrics["per_stage"][stage]["prompt_tokens"]),
                "t3d_prompt_tokens": int(per_stage[stage]["prompt_tokens"]),
                "change": int(per_stage[stage]["prompt_tokens"])
                          - int(t3c_metrics["per_stage"][stage]["prompt_tokens"]),
                "baseline_metrics_path": str(t3c_metrics_path),
            }
            for stage in ("S1", "S2", "S3", "S4", "S5", "S6")
        }
        plan_accuracy_rows = [row["plan_constraint_matches_request"] for row in query_metrics]
        accuracy_rows = [row["refined_constraint_matches_request"] for row in query_metrics]
        metrics = {
            "run_id": run_dir.name,
            "status": "completed",
            "condition": "B0",
            "input_variant": "clean",
            "query_count": len(outputs),
            "query_metrics": query_metrics,
            "constraint_satisfaction": {
                "reference": "requests.satisfying_item_ids",
                "satisfied_count": constraint_satisfied_count,
                "query_count": len(query_metrics),
                "rate": constraint_satisfied_count / len(query_metrics),
            },
            "planner_constraint_accuracy": {
                "matched_refined_constraints": sum(accuracy_rows),
                "query_count": len(accuracy_rows),
                "rate": sum(accuracy_rows) / len(accuracy_rows),
                "matched_plan_constraints": sum(plan_accuracy_rows),
                "plan_rate": sum(plan_accuracy_rows) / len(plan_accuracy_rows),
                "definition": "refined S1 structured constraint equals request ground truth on normalized attribute, operator, and value",
            },
            "exact_at_1": {
                "exact_count": exact_at_1_count,
                "judged_pick_count": len(exact_judged),
                "judged_coverage": len(exact_judged) / len(query_metrics),
                "rate_among_judged": exact_at_1_count / len(exact_judged) if exact_judged else None,
            },
            "per_stage": per_stage,
            "prompt_token_change_vs_t3": prompt_token_change_vs_t3,
            "prompt_token_change_vs_t3b": prompt_token_change_vs_t3b,
            "prompt_token_change_vs_t3c": prompt_token_change_vs_t3c,
            "total_llm_calls": len(llm_calls),
            "total_llm_seconds": sum(float(row.get("seconds") or 0) for row in llm_calls),
            "total_run_seconds": elapsed,
            "model_load_seconds": backend.load_seconds,
            "model_load_peak_resident_bytes": backend.load_peak_resident_bytes,
            "model_load_peak_metal_bytes": backend.load_peak_metal_bytes,
            "peak_resident_bytes": resident_peak,
            "peak_metal_bytes": metal_peak,
            "minimum_available_bytes": min(available_samples),
            "memory_guard": guard_status,
            "model_id": MODEL_ID,
            "model_path": config["model_path"],
        }
        write_json(run_dir / "metrics.json", metrics)
        write_jsonl(run_dir / "query_outputs.jsonl", outputs)
        print(json.dumps({"status": "completed", "run_id": run_dir.name,
                          "llm_calls": len(llm_calls), "total_run_seconds": elapsed}, sort_keys=True), flush=True)
    except TimeoutError as error:
        write_json(run_dir / "timeout.json", {"status": "aborted_timeout", "error": str(error),
                                                "max_runtime_seconds": MAX_RUNTIME_SECONDS})
        raise
    except Exception as error:
        write_json(run_dir / "error.json", {"status": "failed", "type": type(error).__name__, "error": str(error)})
        raise
    finally:
        signal.alarm(0)
        if backend is not None:
            backend.close()


def finalize_guard_metrics(run_dir: Path) -> None:
    paths = load_paths()
    metrics_path = run_dir / "metrics.json"
    guard_path = run_dir / "memory_guard.status.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    guard = json.loads(guard_path.read_text(encoding="utf-8"))
    input_rows = [json.loads(line) for line in (run_dir / "query_inputs.jsonl").read_text(encoding="utf-8").splitlines() if line]
    output_rows = [json.loads(line) for line in (run_dir / "query_outputs.jsonl").read_text(encoding="utf-8").splitlines() if line]
    cases = {case.query_id: case for case in (ShoppingQueryInput.model_validate(row) for row in input_rows)}
    by_output = {str(row["query_id"]): row for row in output_rows}
    query_metrics = []
    for old in metrics["query_metrics"]:
        query_id = str(old["query_id"])
        case = cases[query_id]
        output = by_output[query_id]
        selected = str(output["decision"]["chosen_item_id"])
        picked = next(product for product in case.pool if product.item_id == selected)
        old["context_filtered_pool_size"] = int(output["context_retrieval"]["filtered_pool_size"])
        old["filtered_pool_size"] = int(output["retrieval"]["filtered_pool_size"])
        old["constraint_satisfied"] = constraint_matches(
            picked, case.ground_truth_constraints[0], case.constraint_attribute_aliases
        )
        old["constraint_satisfied_ids_agree"] = selected in set(case.satisfying_item_ids)
        old["plan_constraint_matches_request"] = bool(output["plan_constraint_matches_request"])
        old["refined_constraint_matches_request"] = bool(output["refined_constraint_matches_request"])
        old["planner_constraint_accuracy"] = old["refined_constraint_matches_request"]
        query_metrics.append(old)
    metrics["query_metrics"] = query_metrics
    csr_count = sum(bool(row["constraint_satisfied"]) for row in query_metrics)
    metrics["constraint_satisfaction"] = {
        "reference": "typed catalog fields via structured hard constraint; satisfying_item_ids equality is checked separately",
        "satisfied_count": csr_count,
        "query_count": len(query_metrics),
        "rate": csr_count / len(query_metrics),
        "all_picks_agree_with_satisfying_ids": all(row["constraint_satisfied_ids_agree"] for row in query_metrics),
    }
    plan_matches = [bool(row["plan_constraint_matches_request"]) for row in query_metrics]
    refined_matches = [bool(row["refined_constraint_matches_request"]) for row in query_metrics]
    metrics["planner_constraint_accuracy"] = {
        "matched_plan_constraints": sum(plan_matches),
        "plan_rate": sum(plan_matches) / len(plan_matches),
        "matched_refined_constraints": sum(refined_matches),
        "query_count": len(refined_matches),
        "rate": sum(refined_matches) / len(refined_matches),
        "definition": "parsed structured constraint equals request ground truth on normalized attribute, operator, and value",
    }
    metrics["memory_guard"] = guard
    metrics["peak_resident_bytes"] = max(
        int(metrics.get("peak_resident_bytes") or 0),
        int(guard.get("peak_resident_bytes") or 0),
        int(guard.get("peak_resident_os_bytes") or 0),
    )
    if guard.get("minimum_available_bytes") is not None:
        metrics["minimum_available_bytes"] = min(
            int(metrics.get("minimum_available_bytes") or guard["minimum_available_bytes"]),
            int(guard["minimum_available_bytes"]),
        )
    write_json(metrics_path, metrics)
    project_python = str(paths["project_root"] / ".venv/bin/python")
    smoke_command = [
        "/usr/bin/caffeinate", "-dimsu", project_python,
        str(paths["cgcr_root"] / "scripts/guard_process.py"),
        "--log", str(run_dir / "memory_guard.jsonl"), "--",
        project_python, "-u", str(paths["project_root"] / "scripts/run_smoke.py"),
        "--run-dir", str(run_dir), "--execute",
    ]
    log = {
        "command": smoke_command,
        "status": metrics["status"],
        "llm_calls": metrics["total_llm_calls"],
        "total_llm_seconds": metrics["total_llm_seconds"],
        "total_run_seconds": metrics["total_run_seconds"],
        "memory_guard": guard,
        "all_query_outputs": "query_outputs.jsonl",
        "all_stage_calls": "stage_calls.jsonl",
    }
    (run_dir / "run.log").write_text(json.dumps(log, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    paths = load_paths()
    if args.execute:
        if args.run_dir is None:
            raise ValueError("--execute requires a prepared --run-dir")
        execute_run(args.run_dir.resolve())
    elif args.finalize:
        if args.run_dir is None:
            raise ValueError("--finalize requires a --run-dir")
        finalize_guard_metrics(args.run_dir.resolve())
    else:
        prepare_run(paths, args.run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
