#!/usr/bin/env python3
"""Regenerate T3c requests while preserving T2 splits and pools where possible."""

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
from elsa.data.requests import MIN_SATISFYING_ITEMS, build_request, constraint_is_satisfied, constraint_type_counts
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
    work_dir = paths["project_work"] / "T3c"
    work_dir.mkdir(parents=True, exist_ok=True)

    scan_run_id = (paths["project_work"] / "T2/structured_scan_run.txt").read_text(encoding="utf-8").strip()
    scan_run = paths["project_results"] / scan_run_id
    scan_metrics_path = scan_run / "scan_metrics.json"
    scan_metrics = json.loads(scan_metrics_path.read_text(encoding="utf-8"))
    exclusion = json.loads((data_root / "cgcr_used_queries.json").read_text(encoding="utf-8"))
    prompt_template = (project / "configs/prompts/user_request.txt").read_text(encoding="utf-8")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "_T3c_requests"
    run_dir = paths["project_results"] / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (work_dir / "request_run.txt").write_text(run_id + "\n", encoding="utf-8")
    (run_dir / "stage_calls.jsonl").write_text("", encoding="utf-8")

    config = {
        "run_id": run_id,
        "task": "T3c request regeneration only; no model calls",
        "source_t2_scan_run": scan_run_id,
        "source_files": ["data/elsa/splits/<category>.parquet", "data/elsa/pools/<category>.parquet", "CGCR configs/schemas/<category>.yaml"],
        "seed": SEED,
        "request_min_satisfying_items": MIN_SATISFYING_ITEMS,
        "request_policy": "smallest price ceiling with at least eight pool items and one Exact; else first categorical schema attribute with at least eight matches and one Exact; replace only if neither works",
        "replacement_policy": "next ID from the same seeded full eligible-query shuffle after the original 140 T2 draws; keep the failed row's split and draw_rank; rebuild its pool with T2 BM25 rules",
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
        "constraint_threshold": MIN_SATISFYING_ITEMS,
        "categories": {},
        "replacements": [],
        "filter_agreement_failures": [],
    }
    request_audit: list[dict[str, Any]] = []
    replacement_log: list[dict[str, Any]] = []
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
        source_split_order = [
            str(row["query_id"])
            for split in SPLIT_SIZES
            for row in sorted((entry for entry in split_rows if entry["split"] == split), key=lambda entry: entry["draw_rank"])
        ]
        if source_split_order != shuffled[: sum(SPLIT_SIZES.values())]:
            raise ValueError(f"T2 draws do not match the fixed draw-order prefix for {category}")
        replacement_candidates = iter(shuffled[sum(SPLIT_SIZES.values()):])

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
                attempts.append({"candidate_query_id": candidate_id, "has_qualifying_request": candidate_request is not None})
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
                "reason": "no price or categorical constraint had at least eight satisfying pool items including an Exact item",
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
        target_by_split: dict[str, int] = {}
        for split in ("dev", "test_pool"):
            query_ids = {str(row["query_id"]) for row in split_rows if row["split"] == split}
            target_by_split[split] = sum(bool(actual_ids_by_request[query_id]) for query_id in query_ids)
        request_types = constraint_type_counts(request_rows)
        satisfying_counts = [len(row["satisfying_item_ids"]) for row in request_rows]
        metrics["categories"][category] = {
            "requests_written": len(request_rows),
            "request_type_counts": request_types,
            "qualifying_requests_with_at_least_8_satisfying_items_and_an_exact": len(request_rows),
            "satisfying_items_per_query": {
                "min": min(satisfying_counts),
                "median": statistics.median(satisfying_counts),
                "max": max(satisfying_counts),
            },
            "drawn_per_split": {split: split_counts[split] for split in SPLIT_SIZES},
            "target_candidate_queries_with_at_least_one_satisfying_item": {
                "dev": target_by_split["dev"],
                "test_pool": target_by_split["test_pool"],
            },
            "replacements": [row for row in replacement_log if row["category"] == category],
            "split_sha256": sha256(split_path),
            "pool_sha256": sha256(pool_path),
            "request_sha256": sha256(request_path),
        }
        outputs[category] = {
            "split": str(split_path.relative_to(project)),
            "pool": str(pool_path.relative_to(project)),
            "requests": str(request_path.relative_to(project)),
        }

    metrics["replacements"] = replacement_log
    metrics["outputs"] = outputs
    metrics["all_request_filter_sets_equal"] = not metrics["filter_agreement_failures"]
    write_json(run_dir / "metrics.json", metrics)
    write_json(run_dir / "target_eligibility.json", {"definition": "queries with at least one request-satisfying pool item; clean S3 rank is deferred to T8", "categories": {category: metrics["categories"][category]["target_candidate_queries_with_at_least_one_satisfying_item"] for category in CATEGORIES}})
    write_jsonl(run_dir / "request_filter_audit.jsonl", request_audit)
    write_jsonl(run_dir / "replacements.jsonl", replacement_log)
    (run_dir / "run.log").write_text(
        "T3c request regeneration completed; no model was run.\n"
        + f"T2 source scan run: {scan_run_id}\n"
        + "Request and S2 filter share the same structured catalog matcher.\n",
        encoding="utf-8",
    )

    report_path = project / "docs/data_report.md"
    old_report = report_path.read_text(encoding="utf-8")
    section = [
        "## T3c request regeneration and target eligibility",
        "",
        f"Generated from logged request-only run [`{run_id}`](../results/{run_id}/metrics.json). The run made no model calls and left `stage_calls.jsonl` empty. Split rows, pools, and draw order were preserved except for replacements listed in the run's [`replacements.jsonl`](../results/{run_id}/replacements.jsonl).",
        "",
        "| Category | Requests written | Request types | Satisfying pool items/query min / median / max | Dev queries with a satisfying target candidate | Test-pool queries with a satisfying target candidate | Replacements |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for category in CATEGORIES:
        item = metrics["categories"][category]
        satisfying = item["satisfying_items_per_query"]
        target = item["target_candidate_queries_with_at_least_one_satisfying_item"]
        section.append(
            f"| {category} | {item['requests_written']} | `{json.dumps(item['request_type_counts'], sort_keys=True)}` | {satisfying['min']} / {satisfying['median']} / {satisfying['max']} | {target['dev']} | {target['test_pool']} | {len(item['replacements'])} |"
        )
    section.extend([
        "",
        "The target-candidate counts are pre-ranking: each counted query has at least one pool item in the regenerated request's satisfying set. Clean S3 rank eligibility is deferred to T8. Per-query constraints, satisfying IDs, and exact-match counts are in [`request_filter_audit.jsonl`](../results/" + run_id + "/request_filter_audit.jsonl); category metrics and output hashes are in [`metrics.json`](../results/" + run_id + "/metrics.json). The older T2 category table above remains the T2 draw and pool audit; its request-specific type counts are superseded by this section.",
        "",
    ])
    if "## T3c request regeneration and target eligibility" in old_report:
        old_report = old_report.split("## T3c request regeneration and target eligibility", 1)[0].rstrip() + "\n\n"
    report_path.write_text(old_report.rstrip() + "\n\n" + "\n".join(section), encoding="utf-8")
    print(json.dumps({"status": "completed", "run_id": run_id, "categories": metrics["categories"], "report": "docs/data_report.md"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
