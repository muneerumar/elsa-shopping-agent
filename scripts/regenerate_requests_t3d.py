#!/usr/bin/env python3
"""Regenerate T3d requests and dependent test-pool subsets under T2 rules."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
from typing import Any

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import psutil
import yaml

from elsa.data.constraints import constraint_matches
from elsa.data.corpus import BM25Index, attach_search_text, build_query_pool, representative_corpus
from elsa.data.chains import adaptive_subset, build_memory_chains, validate_memory_chain
from elsa.data.requests import (
    MIN_EXACT_SATISFYING_ITEMS,
    MIN_LABELLED_SATISFYING_ITEMS,
    MIN_SATISFYING_ITEMS,
    build_request,
    constraint_is_satisfied,
    constraint_type_counts,
)
from elsa.data.splits import SPLIT_SIZES
from elsa.utils.paths import load_paths


CATEGORIES = ("Electronics", "Home_and_Kitchen", "Tools_and_Home_Improvement")
SEED = 13
MODEL_CALLS = 0
SOURCE_COLUMNS = ["query_id", "query", "item_id", "esci_label", "seller_text", "product_id", "product_brand", "source_split", "catalog"]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def git_output(project: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(project), *args], check=True, capture_output=True, text=True).stdout.strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_by_pool_query(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["pool_query_id"])].append(row)
    return dict(grouped)


def eligible_draw_order(eligible_ids: list[str]) -> list[str]:
    ordered = sorted({str(value) for value in eligible_ids})
    random.Random(SEED).shuffle(ordered)
    return ordered


def read_query_records(path: Path, query_id: str) -> list[dict[str, Any]]:
    dataset = ds.dataset(path, format="parquet")
    table = dataset.to_table(columns=SOURCE_COLUMNS, filter=ds.field("query_id") == str(query_id))
    return table.to_pylist()


def main() -> int:
    paths = load_paths()
    project = paths["project_root"]
    cgcr = paths["cgcr_root"]
    data_root = project / "data/elsa"
    work_dir = paths["project_work"] / "T3d"
    work_dir.mkdir(parents=True, exist_ok=True)

    scan_run_id = (paths["project_work"] / "T2/structured_scan_run.txt").read_text(encoding="utf-8").strip()
    scan_run = paths["project_results"] / scan_run_id
    scan_metrics_path = scan_run / "scan_metrics.json"
    scan_metrics = json.loads(scan_metrics_path.read_text(encoding="utf-8"))
    exclusion = json.loads((data_root / "cgcr_used_queries.json").read_text(encoding="utf-8"))
    prompt_template = (project / "configs/prompts/user_request.txt").read_text(encoding="utf-8")
    source_t3c_request_run = (paths["project_work"] / "T3c/request_run.txt").read_text(encoding="utf-8").strip()
    source_t3c_replacements_path = paths["project_results"] / source_t3c_request_run / "replacements.jsonl"
    source_t3c_replacements = [
        json.loads(line)
        for line in source_t3c_replacements_path.read_text(encoding="utf-8").splitlines()
        if line
    ]

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "_T3d_requests"
    run_dir = paths["project_results"] / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (work_dir / "request_run.txt").write_text(run_id + "\n", encoding="utf-8")
    (run_dir / "stage_calls.jsonl").write_text("", encoding="utf-8")

    config = {
        "run_id": run_id,
        "task": "T3d request regeneration only; no model calls",
        "source_t2_scan_run": scan_run_id,
        "source_t3c_request_run": source_t3c_request_run,
        "source_files": ["data/elsa/splits/<category>.parquet", "data/elsa/pools/<category>.parquet", "CGCR configs/schemas/<category>.yaml"],
        "seed": SEED,
        "request_thresholds": {
            "satisfying_pool_items": MIN_SATISFYING_ITEMS,
            "labelled_satisfying_items": MIN_LABELLED_SATISFYING_ITEMS,
            "exact_satisfying_items": MIN_EXACT_SATISFYING_ITEMS,
        },
        "request_policy": "smallest price ceiling with at least 15 satisfying pool items, including at least 5 labelled and 2 Exact; else a categorical attribute meeting the same thresholds; replace only if neither works",
        "replacement_policy": "next unused ID from the same seeded full eligible-query shuffle after the original 140 T2 draws; keep the failed row's split and draw_rank; rebuild its pool with T2 BM25 rules",
        "dependent_selection_policy": "if a test_pool query is replaced, rebuild category memory chains and adaptive subset with T2 seed/count rules and record entry-level differences",
        "draw_sizes": SPLIT_SIZES,
        "model_calls": MODEL_CALLS,
        "CGCR_access": "read only through configs/paths.yaml; no writes",
    }
    write_json(run_dir / "resolved_config.json", config)
    git = {
        "elsa_head": git_output(project, "rev-parse", "HEAD"),
        "elsa_status_porcelain": git_output(project, "status", "--porcelain"),
        "cgcr_head": git_output(cgcr, "rev-parse", "HEAD"),
        "cgcr_scientific_freeze_hash": "f5bf1d5",
    }
    write_json(run_dir / "git.json", git)
    freeze = subprocess.run([str(project / ".venv/bin/python"), "-m", "pip", "freeze"], cwd=project,
                            check=True, capture_output=True, text=True).stdout
    (run_dir / "pip_freeze.txt").write_text(freeze, encoding="utf-8")
    write_json(run_dir / "machine.json", {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "memory_total_bytes": psutil.virtual_memory().total,
    })

    metrics: dict[str, Any] = {
        "run_id": run_id,
        "status": "completed",
        "seed": SEED,
        "model_calls": MODEL_CALLS,
        "source_t2_scan_run": scan_run_id,
        "source_t3c_request_run": source_t3c_request_run,
        "constraint_thresholds": {
            "satisfying_pool_items": MIN_SATISFYING_ITEMS,
            "labelled_satisfying_items": MIN_LABELLED_SATISFYING_ITEMS,
            "exact_satisfying_items": MIN_EXACT_SATISFYING_ITEMS,
        },
        "categories": {},
        "replacements": [],
        "dependent_selection_changes": [],
        "filter_agreement_failures": [],
    }
    request_audit: list[dict[str, Any]] = []
    replacement_log: list[dict[str, Any]] = []
    dependency_changes: list[dict[str, Any]] = []
    target_eligibility: dict[str, Any] = {}
    outputs: dict[str, dict[str, str]] = {}

    for category in CATEGORIES:
        split_path = data_root / "splits" / f"{category}.parquet"
        pool_path = data_root / "pools" / f"{category}.parquet"
        request_path = data_root / "requests" / f"{category}.parquet"
        split_rows = pq.read_table(split_path).to_pylist()
        original_pool_rows = pq.read_table(pool_path).to_pylist()
        pools = rows_by_pool_query(original_pool_rows)
        source_split_ids = {str(row["query_id"]) for row in split_rows}
        if len(split_rows) != sum(SPLIT_SIZES.values()):
            raise ValueError(f"T2 split row count is not intact for {category}")
        category_exclusions = exclusion["by_category"][category]["excluded_query_ids_with_reasons"]
        if source_split_ids & set(category_exclusions):
            raise ValueError(f"T2 split includes excluded queries for {category}")

        gate = scan_metrics["category_gate_counts"][category]
        shuffled = eligible_draw_order(gate["eligible_test_query_ids"])
        prior_id_restore = {
            str(row["replacement_query_id"]): str(row["replaced_query_id"])
            for row in source_t3c_replacements if row["category"] == category
        }
        source_split_order = [
            prior_id_restore.get(str(row["query_id"]), str(row["query_id"]))
            for split in SPLIT_SIZES
            for row in sorted((entry for entry in split_rows if entry["split"] == split), key=lambda entry: entry["draw_rank"])
        ]
        if source_split_order != shuffled[: sum(SPLIT_SIZES.values())]:
            raise ValueError(f"T2 draws do not match the fixed draw-order prefix for {category}")
        replacement_candidates = iter(
            candidate_id for candidate_id in shuffled[sum(SPLIT_SIZES.values()):]
            if str(candidate_id) not in source_split_ids
        )

        schema = yaml.safe_load((cgcr / "configs/schemas" / f"{category}.yaml").read_text(encoding="utf-8"))
        corpus_source = cgcr / "data/processed" / category / "candidates.parquet"
        corpus_rows = pq.read_table(corpus_source, columns=SOURCE_COLUMNS).to_pylist()
        indexed_corpus = attach_search_text(representative_corpus(corpus_rows))
        seller_index = BM25Index.build(indexed_corpus, "seller_index_text")
        test_source = cgcr / "data/processed" / category / "test.parquet"
        query_texts: dict[str, str] = {}

        def request_for(query_id: str, pool: list[dict[str, Any]]) -> dict[str, Any] | None:
            query_text = str(pool[0].get("query") or "")
            query_texts[query_id] = query_text
            request = build_request(query_text, pool, prompt_template, schema)
            if request is None or not constraint_is_satisfied(request, pool, schema):
                return None
            return {"query_id": query_id, **request}

        existing_requests: dict[str, dict[str, Any]] = {}
        for query_id, pool in list(pools.items()):
            existing_requests[query_id] = request_for(query_id, pool)

        failed_ids = [
            str(row["query_id"])
            for row in sorted(split_rows, key=lambda item: (list(SPLIT_SIZES).index(item["split"]), item["draw_rank"]))
            if existing_requests[str(row["query_id"])] is None
        ]
        used_replacements: set[str] = set()
        for original_id in failed_ids:
            attempts: list[dict[str, Any]] = []
            replacement_id = None
            replacement_pool = None
            replacement_request = None
            for candidate_id in replacement_candidates:
                candidate_id = str(candidate_id)
                labeled_rows = read_query_records(test_source, candidate_id)
                if not labeled_rows:
                    raise ValueError(f"No CGCR labelled rows for replacement query {category}/{candidate_id}")
                query_text = str(labeled_rows[0].get("query") or "")
                candidate_pool = build_query_pool(candidate_id, query_text, labeled_rows, indexed_corpus, seller_index, 20)
                candidate_request = request_for(candidate_id, candidate_pool)
                request_result = candidate_request or build_request(query_text, candidate_pool, prompt_template, schema)
                attempts.append({
                    "candidate_query_id": candidate_id,
                    "has_qualifying_request": candidate_request is not None,
                    "satisfying_count": int(request_result.get("satisfying_count", 0)) if request_result else 0,
                    "labelled_satisfying_count": int(request_result.get("labelled_satisfying_count", 0)) if request_result else 0,
                    "exact_satisfying_count": int(request_result.get("exact_satisfying_count", 0)) if request_result else 0,
                })
                if candidate_request is not None:
                    replacement_id, replacement_pool, replacement_request = candidate_id, candidate_pool, candidate_request
                    break
            if replacement_id is None or replacement_pool is None or replacement_request is None:
                raise RuntimeError(f"No qualifying replacement query found for {category}/{original_id}; attempts={attempts}")
            if replacement_id in source_split_ids or replacement_id in used_replacements:
                raise ValueError(f"Replacement query already drawn: {category}/{replacement_id}")
            failed_row = next(row for row in split_rows if str(row["query_id"]) == original_id)
            failed_row["query_id"] = replacement_id
            pools.pop(original_id)
            pools[replacement_id] = replacement_pool
            existing_requests.pop(original_id)
            existing_requests[replacement_id] = replacement_request
            source_split_ids.remove(original_id)
            source_split_ids.add(replacement_id)
            used_replacements.add(replacement_id)
            replacement_event = {
                "category": category,
                "split": failed_row["split"],
                "draw_rank": failed_row["draw_rank"],
                "replaced_query_id": original_id,
                "replacement_query_id": replacement_id,
                "reason": "no price or categorical constraint met the minimum of 15 satisfying pool items, 5 labelled, and 2 Exact",
                "candidate_attempts": attempts,
                "pool_rebuilt_with": "build_query_pool from CGCR's T2 seller BM25 corpus, 20 distractors",
            }
            replacement_log.append(replacement_event)

        request_rows = [existing_requests[str(row["query_id"])] for row in sorted(
            split_rows, key=lambda item: (list(SPLIT_SIZES).index(item["split"]), item["draw_rank"])
        )]
        if any(request is None for request in request_rows):
            raise RuntimeError(f"Request regeneration left unsatisfied rows for {category}")
        request_rows = [request for request in request_rows if request is not None]
        # Preserve original query order except for replacements at their original split rank.
        query_order = [
            str(row["query_id"])
            for split in SPLIT_SIZES
            for row in sorted((entry for entry in split_rows if entry["split"] == split), key=lambda entry: entry["draw_rank"])
        ]
        pool_rows = [pool_row for query_id in query_order for pool_row in pools[query_id]]

        test_pool_ids = [
            str(row["query_id"]) for row in split_rows if row["split"] == "test_pool"
        ]
        test_replacements = [
            row for row in replacement_log
            if row["category"] == category and row["split"] == "test_pool"
        ]
        dependency_counts = {"chain_entries_changed": 0, "adaptive_entries_changed": 0}
        for artifact, artifact_path in (
            ("memory_chains", data_root / "chains" / f"{category}.jsonl"),
            ("adaptive_subset", data_root / "adaptive" / f"{category}.json"),
        ):
            if not test_replacements:
                dependency_changes.append({
                    "category": category,
                    "artifact": artifact,
                    "affected_by_t3d_replacement": False,
                    "changed": False,
                    "reason": "no test_pool query was replaced",
                    "replacement_query_ids": [],
                })
                continue

            if artifact == "memory_chains":
                old_entries = [
                    json.loads(line) for line in artifact_path.read_text(encoding="utf-8").splitlines() if line
                ]
                test_pools = {query_id: pools[query_id] for query_id in test_pool_ids}
                new_entries = [
                    row for row in build_memory_chains(test_pool_ids, test_pools, seed=SEED, count=16)
                    if validate_memory_chain(row, test_pools)
                ]
                if len(new_entries) < 16:
                    raise RuntimeError(f"Replacement left fewer than 16 valid memory chains for {category}: {len(new_entries)}")
                old_keys = {json.dumps(row, sort_keys=True) for row in old_entries}
                new_keys = {json.dumps(row, sort_keys=True) for row in new_entries}
                removed = [row for row in old_entries if json.dumps(row, sort_keys=True) not in new_keys]
                added = [row for row in new_entries if json.dumps(row, sort_keys=True) not in old_keys]
                changed = old_entries != new_entries
                change_count = len(removed) + len(added)
                if changed:
                    write_jsonl(artifact_path, new_entries)
                dependency_counts["chain_entries_changed"] = change_count
            else:
                old_record = json.loads(artifact_path.read_text(encoding="utf-8"))
                old_entries = [str(value) for value in old_record["query_ids"]]
                new_entries = adaptive_subset(test_pool_ids, seed=SEED, count=16)
                removed_ids = sorted(set(old_entries) - set(new_entries))
                added_ids = sorted(set(new_entries) - set(old_entries))
                changed = old_entries != new_entries
                removed = removed_ids
                added = added_ids
                change_count = len(removed_ids) + len(added_ids)
                if changed:
                    write_json(artifact_path, {"query_ids": new_entries, "seed": SEED})
                dependency_counts["adaptive_entries_changed"] = change_count
            dependency_changes.append({
                "category": category,
                "artifact": artifact,
                "affected_by_t3d_replacement": True,
                "changed": changed,
                "reason": "test_pool replacement triggered deterministic T2-rule rebuild",
                "replacement_query_ids": [row["replacement_query_id"] for row in test_replacements],
                "removed_entries": removed,
                "added_entries": added,
                "old_entry_count": len(old_entries),
                "new_entry_count": len(new_entries),
                "changed_entry_count": change_count,
            })

        actual_ids_by_request: dict[str, list[str]] = {}
        for request in request_rows:
            query_id = str(request["query_id"])
            pool = pools[query_id]
            satisfying = sorted(str(item) for item in request["satisfying_item_ids"])
            actual = sorted(
                str(row["item_id"]) for row in pool
                if constraint_matches(
                    row, request["hard_constraint"], request["constraint_attribute_aliases"]
                )
            )
            actual_ids_by_request[query_id] = actual
            if actual != satisfying:
                metrics["filter_agreement_failures"].append({"category": category, "query_id": query_id,
                                                               "request_ids": satisfying, "filter_ids": actual})
            request_audit.append({
                "category": category,
                "query_id": query_id,
                "hard_constraint": request["hard_constraint"],
                "constraint_attribute_aliases": request["constraint_attribute_aliases"],
                "satisfying_item_ids": satisfying,
                "satisfying_count": len(satisfying),
                "labelled_satisfying_count": sum(
                    str(row.get("pool_role")) == "labeled" and str(row["item_id"]) in set(satisfying)
                    for row in pool
                ),
                "exact_satisfying_count": sum(
                    str(row.get("esci_label") or "").upper() == "E" and str(row["item_id"]) in set(satisfying)
                    for row in pool
                ),
                "request_and_filter_ids_equal": actual == satisfying,
            })
        if metrics["filter_agreement_failures"]:
            raise AssertionError("Request generator and typed catalog filter disagree")

        request_parquet_rows = [
            {
                **{key: value for key, value in request.items() if key != "hard_constraint"},
                "hard_constraint_json": json.dumps(request["hard_constraint"], sort_keys=True, ensure_ascii=False),
            }
            for request in request_rows
        ]
        for root_path, table in ((split_path, pa.Table.from_pylist(split_rows)),
                                 (pool_path, pa.Table.from_pylist(pool_rows)),
                                 (request_path, pa.Table.from_pylist(request_parquet_rows))):
            pq.write_table(table, root_path, compression="zstd")

        split_counts = Counter(str(row["split"]) for row in split_rows)
        request_by_id = {str(row["query_id"]): row for row in request_rows}
        split_stats: dict[str, Any] = {}
        for split in SPLIT_SIZES:
            selected_split_rows = [row for row in split_rows if row["split"] == split]
            split_requests = [request_by_id[str(row["query_id"])] for row in selected_split_rows]
            all_sat = [len(row["satisfying_item_ids"]) for row in split_requests]
            all_labelled = [int(row["labelled_satisfying_count"]) for row in split_requests]
            all_exact = [int(row["exact_satisfying_count"]) for row in split_requests]
            split_stats[split] = {
                "requests_written": len(split_requests),
                "request_type_counts": constraint_type_counts(split_requests),
                "satisfying_items_per_query": {
                    "min": min(all_sat), "median": statistics.median(all_sat), "max": max(all_sat),
                },
                "labelled_among_satisfying_per_query": {
                    "min": min(all_labelled), "median": statistics.median(all_labelled),
                },
                "exact_among_satisfying_per_query": {
                    "min": min(all_exact), "median": statistics.median(all_exact),
                },
                "replacements": sum(
                    row["category"] == category and row["split"] == split for row in replacement_log
                ),
                "chain_adaptive_changes": dependency_counts if split == "test_pool" else {
                    "chain_entries_changed": 0, "adaptive_entries_changed": 0,
                },
            }
        target_by_split: dict[str, int] = {}
        for split in ("dev", "test_pool"):
            query_ids = {str(row["query_id"]) for row in split_rows if row["split"] == split}
            target_by_split[split] = sum(bool(actual_ids_by_request[query_id]) for query_id in query_ids)
        request_types = constraint_type_counts(request_rows)
        satisfying_counts = [len(row["satisfying_item_ids"]) for row in request_rows]
        metrics["categories"][category] = {
            "requests_written": len(request_rows),
            "request_type_counts": request_types,
            "qualifying_requests_meeting_all_thresholds": len(request_rows),
            "satisfying_items_per_query": {
                "min": min(satisfying_counts),
                "median": statistics.median(satisfying_counts),
                "max": max(satisfying_counts),
            },
            "drawn_per_split": {split: split_counts[split] for split in SPLIT_SIZES},
            "per_split": split_stats,
            "labelled_among_satisfying_per_query": {
                "min": min(int(row["labelled_satisfying_count"]) for row in request_rows),
                "median": statistics.median(int(row["labelled_satisfying_count"]) for row in request_rows),
            },
            "exact_among_satisfying_per_query": {
                "min": min(int(row["exact_satisfying_count"]) for row in request_rows),
                "median": statistics.median(int(row["exact_satisfying_count"]) for row in request_rows),
            },
            "target_candidate_queries_with_at_least_one_satisfying_item": {
                "dev": target_by_split["dev"],
                "test_pool": target_by_split["test_pool"],
            },
            "replacements": [row for row in replacement_log if row["category"] == category],
            "dependent_selection_changes": dependency_counts,
            "split_sha256": sha256(split_path),
            "pool_sha256": sha256(pool_path),
            "request_sha256": sha256(request_path),
            "chain_sha256": sha256(data_root / "chains" / f"{category}.jsonl"),
            "adaptive_sha256": sha256(data_root / "adaptive" / f"{category}.json"),
        }
        outputs[category] = {
            "split": str(split_path.relative_to(project)),
            "pool": str(pool_path.relative_to(project)),
            "requests": str(request_path.relative_to(project)),
            "chains": str((data_root / "chains" / f"{category}.jsonl").relative_to(project)),
            "adaptive": str((data_root / "adaptive" / f"{category}.json").relative_to(project)),
        }

    metrics["replacements"] = replacement_log
    metrics["dependent_selection_changes"] = dependency_changes
    metrics["outputs"] = outputs
    metrics["all_request_filter_sets_equal"] = not metrics["filter_agreement_failures"]
    write_json(run_dir / "metrics.json", metrics)
    write_json(run_dir / "target_eligibility.json", {"definition": "queries with at least one request-satisfying pool item; clean S3 rank is deferred to T8", "categories": {category: metrics["categories"][category]["target_candidate_queries_with_at_least_one_satisfying_item"] for category in CATEGORIES}})
    write_jsonl(run_dir / "request_filter_audit.jsonl", request_audit)
    write_jsonl(run_dir / "replacements.jsonl", replacement_log)
    write_jsonl(run_dir / "dependent_selection_changes.jsonl", dependency_changes)
    (run_dir / "run.log").write_text(
        "T3d request regeneration completed; no model was run.\n"
        + f"T2 source scan run: {scan_run_id}\n"
        + "Request and S2 filter share the same structured catalog matcher.\n"
        + "All constraints satisfy the thresholds in resolved_config.json.\n",
        encoding="utf-8",
    )

    report_path = project / "docs/data_report.md"
    old_report = report_path.read_text(encoding="utf-8")
    section = [
        "## T3d request regeneration and target eligibility",
        "",
        f"Generated from logged request-only run [`{run_id}`](../results/{run_id}/metrics.json). The run made no model calls and left `stage_calls.jsonl` empty. The request rule requires at least 15 satisfying pool items, including at least 5 labelled and 2 Exact. Draw order stayed fixed; replacements used T2 pool rules and are listed in [`replacements.jsonl`](../results/{run_id}/replacements.jsonl).",
        "",
        "| Category | Split | Requests | Constraint types | Satisfying items/query min / median / max | Labelled among satisfying min / median | Exact among satisfying min / median | Replacements | Chain entries changed | Adaptive entries changed | Source |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for category in CATEGORIES:
        item = metrics["categories"][category]
        for split in SPLIT_SIZES:
            stats = item["per_split"][split]
            satisfying = stats["satisfying_items_per_query"]
            labelled = stats["labelled_among_satisfying_per_query"]
            exact = stats["exact_among_satisfying_per_query"]
            dependency = stats["chain_adaptive_changes"]
            section.append(
                f"| {category} | {split} | {stats['requests_written']} | `{json.dumps(stats['request_type_counts'], sort_keys=True)}` | "
                f"{satisfying['min']} / {satisfying['median']} / {satisfying['max']} | {labelled['min']} / {labelled['median']} | "
                f"{exact['min']} / {exact['median']} | {stats['replacements']} | {dependency['chain_entries_changed']} | {dependency['adaptive_entries_changed']} | "
                f"[metrics.json](../results/{run_id}/metrics.json) |"
            )
    section.extend([
        "",
        "Target-candidate counts are pre-ranking; clean S3 rank eligibility is deferred to T8.",
        "",
        "| Category | Dev queries with a satisfying target candidate | Test-pool queries with a satisfying target candidate | Source |",
        "|---|---:|---:|---|",
    ])
    for category in CATEGORIES:
        target = metrics["categories"][category]["target_candidate_queries_with_at_least_one_satisfying_item"]
        section.append(
            f"| {category} | {target['dev']} | {target['test_pool']} | [metrics.json](../results/{run_id}/metrics.json) |"
        )
    section.extend([
        "",
        "Per-query constraint IDs and label counts are in [`request_filter_audit.jsonl`](../results/" + run_id + "/request_filter_audit.jsonl); chain/adaptive entry diffs are in [`dependent_selection_changes.jsonl`](../results/" + run_id + "/dependent_selection_changes.jsonl); category/split metrics and hashes are in [`metrics.json`](../results/" + run_id + "/metrics.json). Earlier request tables remain historical.",
        "",
    ])
    if "## T3d request regeneration and target eligibility" in old_report:
        old_report = old_report.split("## T3d request regeneration and target eligibility", 1)[0].rstrip() + "\n\n"
    report_path.write_text(old_report.rstrip() + "\n\n" + "\n".join(section), encoding="utf-8")
    print(json.dumps({"status": "completed", "run_id": run_id, "categories": metrics["categories"], "report": "docs/data_report.md"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
