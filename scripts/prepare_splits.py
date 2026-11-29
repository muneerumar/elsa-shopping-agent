#!/usr/bin/env python3
"""Draw T2 queries, construct requests/pools/chains, and log a data report."""

from __future__ import annotations

import json
import hashlib
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from elsa.data.chains import adaptive_subset, build_memory_chains, validate_memory_chain
from elsa.data.corpus import BM25Index, attach_search_text, build_query_pool, representative_corpus
from elsa.data.requests import build_request, constraint_is_satisfied, constraint_type_counts
from elsa.data.splits import SPLIT_SIZES, draw_queries, split_table, validate_draws
from elsa.utils.paths import load_paths


CATEGORIES = ("Electronics", "Home_and_Kitchen", "Tools_and_Home_Improvement")
SEED = 13
MODEL_CALLS = 0
SOURCE_COLUMNS = ["query_id", "query", "item_id", "esci_label", "seller_text", "product_id", "product_brand", "source_split", "catalog"]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def split_rows(draws: dict[str, list[str]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split in SPLIT_SIZES:
        for rank, query_id in enumerate(draws[split], start=1):
            rows.append({"query_id": query_id, "split": split, "draw_rank": rank})
    return rows


def read_records(path: Path, query_ids: set[str] | None = None) -> list[dict[str, Any]]:
    table = pq.read_table(path, columns=SOURCE_COLUMNS)
    rows = table.to_pylist()
    if query_ids is not None:
        rows = [row for row in rows if str(row.get("query_id")) in query_ids]
    return rows


def write_index(index: BM25Index, path: Path, category: str, source_field: str, renderer_hook: str | None = None) -> None:
    jsonl(path.with_suffix(".jsonl"), list(index.index_rows()))
    write_json(path.with_suffix(".meta.json"), {
        "category": category,
        "source_field": source_field,
        "document_count": len(index.item_ids),
        "average_document_length": index.average_length,
        "vocabulary_size": len(index.document_frequencies),
        "k1": index.k1,
        "b": index.b,
        "neutral_renderer_hook": renderer_hook,
    })


def markdown_report(run_id: str, metrics: dict[str, Any], run_rel: str) -> str:
    lines = [
        "# T2 data report",
        "",
        f"Generated from logged run [`{run_id}`]({run_rel}/metrics.json). No model was run; the run's `stage_calls.jsonl` is empty.",
        "",
        "## Exclusion scan",
        "",
        f"Structured scan counts: files scanned **{metrics['scan']['files_scanned']}**, bytes scanned **{metrics['scan']['bytes_scanned']}**, files skipped **{metrics['scan']['files_skipped']}**. Exact file-skip reasons, excluded preparation directories, matched-ID lists and inventory evidence are in [`metrics.json`]({run_rel}/metrics.json), [`scan_metrics.json`]({run_rel}/scan_metrics.json), [`scan_manifest.jsonl`]({run_rel}/scan_manifest.jsonl), and [`inventory_decisions.jsonl`]({run_rel}/inventory_decisions.jsonl).",
        "",
        "Skipped-file reasons (the byte total is the sum of file sizes for scanned structured inputs):",
        "",
        "| Skip reason | Files |",
        "|---|---:|",
    ]
    for reason, count in sorted(metrics["scan"]["files_skipped_by_reason"].items()):
        lines.append(f"| `{reason}` | {count} |")
    lines.extend([
        "",
        "The excluded `results/*_T1_sources/**` and `results/*_T2_data/**` directories are listed in the scan metrics; CGCR `docs/data_report.md` identifies those runs as data-preparation inventories without model runs or evaluation.",
        "",
        "The scan reads query-ID values only from the approved structured keys and parquet columns. Inventory files are kept out of the usage exclusion only when the command is a preparation/inspection script and the run evidence supports zero model calls; other matched test candidates are excluded.",
        "",
        "## Category counts",
        "",
        "| Category | Qualifying universe | Test candidates before exclusion | Dev source IDs | Pilot source IDs | Annotation source IDs | Referenced test IDs | Test IDs excluded | Eligible after exclusion | Construction | Dev draw | Test pool | Labelled items/query min / median / max | Constraint types | Valid memory chains | Adaptive subset |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ])
    for category in CATEGORIES:
        item = metrics["categories"][category]
        labels = item["labelled_items_per_query"]
        lines.append(
            f"| {category} | {item['qualifying_universe_before_exclusion']} | {item['test_qualifying_before_exclusion']} | {item['excluded_dev_ids_from_source']} | {item['excluded_pilot_ids_from_source']} | {item['excluded_annotation_ids_from_source']} | {item['referenced_test_candidate_ids']} | {item['excluded_test_candidate_ids']} | {item['test_qualifying_after_exclusion']} | {item['drawn_per_split']['construction']} | {item['drawn_per_split']['dev']} | {item['drawn_per_split']['test_pool']} | {labels['min']} / {labels['median']} / {labels['max']} | `{json.dumps(item['constraint_type_counts'], sort_keys=True)}` | {item['valid_memory_chain_count']} | {item['adaptive_subset_count']} |"
        )
    lines.extend([
        "",
        f"The query-ID exclusion reasons are stored in [`cgcr_used_queries.json`](../data/elsa/cgcr_used_queries.json); source/category contribution counts are in [`exclusion_source_counts.jsonl`]({run_rel}/exclusion_source_counts.jsonl). Draws are saved under `data/elsa/splits/`, request constraints under `data/elsa/requests/`, pools under `data/elsa/pools/`, BM25 indexes under `data/elsa/indexes/`, and chains/adaptive subsets under `data/elsa/chains/` and `data/elsa/adaptive/`.",
        "",
        "ELSA's catalog BM25 index includes catalog fields now and leaves a renderer hook for CGCR neutral rendering in T7.",
        "",
        f"Every reported count is derived from this logged run's [`metrics.json`]({run_rel}/metrics.json); the complete category-level scan counts and source ledgers are stored with the run.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    paths = load_paths()
    project = paths["project_root"]
    cgcr = paths["cgcr_root"]
    data_root = project / "data" / "elsa"
    work_root = paths["project_work"] / "T2"
    run_id_path = work_root / "structured_scan_run.txt"
    if not run_id_path.is_file():
        raise FileNotFoundError("Run scripts/scan_t2_exclusions.py before preparing T2 data")
    run_id = run_id_path.read_text(encoding="utf-8").strip()
    run_dir = paths["project_results"] / run_id
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Missing logged T2 scan run: {run_dir}")
    scan_metrics = None
    for candidate in (run_dir / "scan_metrics.json", run_dir / "metrics.json"):
        if candidate.is_file():
            parsed = json.loads(candidate.read_text(encoding="utf-8"))
            if "category_gate_counts" in parsed and "inventory_decisions" in parsed:
                scan_metrics = parsed
                break
    if scan_metrics is None:
        raise RuntimeError(f"No intact structured-scan metrics found in {run_dir}")
    if scan_metrics.get("scan_errors"):
        raise RuntimeError(f"Structured scan has errors; cannot safely draw: {scan_metrics['scan_errors']}")
    (run_dir / "scan_metrics.json").write_text(json.dumps(scan_metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    project_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project, check=True, capture_output=True, text=True).stdout.strip()
    project_status = subprocess.run(["git", "status", "--porcelain"], cwd=project, check=True, capture_output=True, text=True).stdout.rstrip("\n")
    diff = subprocess.run(["git", "diff", "--binary", "HEAD"], cwd=project, check=True, capture_output=True).stdout
    untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"], cwd=project, check=True, capture_output=True, text=True).stdout.splitlines()
    worktree_hash = hashlib.sha256()
    worktree_hash.update(diff)
    for relative in sorted(untracked):
        path = project / relative
        if path.is_file():
            worktree_hash.update(relative.encode("utf-8"))
            worktree_hash.update(path.read_bytes())
    (run_dir / "git.txt").write_text(
        (run_dir / "git.txt").read_text(encoding="utf-8")
        + f"ELSA_WORKTREE_DIFF_SHA256: {worktree_hash.hexdigest()}\nELSA_STATUS_PORCELAIN:\n{project_status}\n",
        encoding="utf-8",
    )
    exclusion = json.loads((data_root / "cgcr_used_queries.json").read_text(encoding="utf-8"))
    prompt_template = (project / "configs" / "prompts" / "user_request.txt").read_text(encoding="utf-8")

    pending: dict[str, dict[str, Any]] = {}
    gate_failures: list[dict[str, Any]] = []
    for category in CATEGORIES:
        gate = scan_metrics["category_gate_counts"][category]
        if gate["test_qualifying_after_exclusion"] < sum(SPLIT_SIZES.values()):
            gate_failures.append({
                "category": category,
                "gate": "minimum_eligible_queries",
                "eligible": gate["test_qualifying_after_exclusion"],
                "required": sum(SPLIT_SIZES.values()),
            })
            continue
        eligible = gate["eligible_test_query_ids"]
        excluded = exclusion["by_category"][category]["excluded_query_ids_with_reasons"].keys()
        draws = draw_queries(eligible, seed=SEED)
        validate_draws(draws, excluded)
        split_query_ids = {query_id for values in draws.values() for query_id in values}
        test_path = paths["cgcr_data_processed"] / category / "test.parquet"
        all_labeled_rows = read_records(test_path, split_query_ids)
        by_query: dict[str, list[dict[str, Any]]] = defaultdict(list)
        query_text: dict[str, str] = {}
        for row in all_labeled_rows:
            query_id = str(row["query_id"])
            by_query[query_id].append(row)
            query_text[query_id] = str(row.get("query") or "")
        if set(by_query) != split_query_ids:
            raise ValueError(f"Selected query labels missing for {category}: {sorted(split_query_ids - set(by_query))[:5]}")

        corpus_source = paths["cgcr_data_processed"] / category / "candidates.parquet"
        source_corpus = read_records(corpus_source)
        corpus = representative_corpus(source_corpus)
        indexed = attach_search_text(corpus)
        seller_index = BM25Index.build(indexed, "seller_index_text")
        catalog_index = BM25Index.build(indexed, "catalog_index_text")
        schema_path = cgcr / "configs" / "schemas" / f"{category}.yaml"
        schema = yaml.safe_load(schema_path.read_text(encoding="utf-8"))

        pools: dict[str, list[dict[str, Any]]] = {}
        request_rows: list[dict[str, Any]] = []
        constraint_failures = 0
        for split in SPLIT_SIZES:
            for query_id in draws[split]:
                pool = build_query_pool(query_id, query_text[query_id], by_query[query_id], indexed, seller_index, 20)
                pools[query_id] = pool
                request = build_request(query_text[query_id], pool, prompt_template, schema)
                if request is None or not constraint_is_satisfied(request, pool, schema):
                    constraint_failures += 1
                    continue
                request_rows.append({"query_id": query_id, **request})

        test_pool_ids = draws["test_pool"]
        chains = build_memory_chains(test_pool_ids, pools, seed=SEED, count=16)
        chains_valid = [row for row in chains if validate_memory_chain(row, pools)]
        adaptive_ids = adaptive_subset(test_pool_ids, seed=SEED, count=16)
        if constraint_failures:
            gate_failures.append({
                "category": category,
                "gate": "unsatisfiable_request_constraints",
                "unsatisfied_query_count": constraint_failures,
                "drawn_query_count": len(split_query_ids),
            })
        if len(chains_valid) < 16:
            gate_failures.append({
                "category": category,
                "gate": "valid_memory_chains",
                "valid_chain_count": len(chains_valid),
                "required": 16,
            })
        labeled_counts = [sum(row.get("pool_role") == "labeled" for row in pool) for pool in pools.values()]
        constraint_counts = constraint_type_counts(request_rows)
        pending[category] = {
            "draws": draws,
            "pools": pools,
            "requests": request_rows,
            "seller_index": seller_index,
            "catalog_index": catalog_index,
            "schema": schema,
            "chains": chains_valid,
            "adaptive_ids": adaptive_ids,
            "labelled_counts": labeled_counts,
            "constraint_type_counts": constraint_counts,
            "constraint_failures": constraint_failures,
        }
        del source_corpus, corpus, indexed

    metrics: dict[str, Any] = {
        "run_id": run_id,
        "status": "stopped_gate" if gate_failures else "completed",
        "seed": SEED,
        "draw_order": list(SPLIT_SIZES),
        "draw_sizes": SPLIT_SIZES,
        "model_calls": MODEL_CALLS,
        "scan": {
            key: scan_metrics[key]
            for key in ("files_scanned", "files_scanned_by_extension", "bytes_scanned", "files_skipped", "files_skipped_by_reason", "unreadable_directories", "excluded_results_directories", "inventory_decision_count", "inventory_file_count")
        },
        "scan_errors": scan_metrics["scan_errors"],
        "categories": {},
        "gate_failures": gate_failures,
    }
    for category in CATEGORIES:
        gate = scan_metrics["category_gate_counts"][category]
        entry: dict[str, Any] = {
            "qualifying_universe_before_exclusion": gate["qualifying_universe_before_exclusion"],
            "test_qualifying_before_exclusion": gate["test_qualifying_before_exclusion"],
            "referenced_test_candidate_ids": gate["referenced_test_candidate_ids_after_inventory_decisions"],
            "excluded_dev_ids_from_source": gate["excluded_dev_ids_from_source"],
            "excluded_pilot_ids_from_source": gate["excluded_pilot_ids_from_source"],
            "excluded_annotation_ids_from_source": gate["excluded_annotation_ids_from_source"],
            "inventory_matched_candidate_ids_union": gate["inventory_matched_candidate_ids_union"],
            "excluded_test_candidate_ids": gate["test_candidates_excluded"],
            "test_qualifying_after_exclusion": gate["test_qualifying_after_exclusion"],
            "drawn_per_split": {split: len(pending.get(category, {}).get("draws", {}).get(split, [])) for split in SPLIT_SIZES},
        }
        if category in pending:
            item = pending[category]
            values = item["labelled_counts"]
            entry.update({
                "labelled_items_per_query": {
                    "min": min(values),
                    "median": statistics.median(values),
                    "max": max(values),
                },
                "constraint_type_counts": item["constraint_type_counts"],
                "unsatisfiable_constraint_query_count": item["constraint_failures"],
                "valid_memory_chain_count": len(item["chains"]),
                "adaptive_subset_count": len(item["adaptive_ids"]),
            })
        metrics["categories"][category] = entry

    if gate_failures:
        write_json(run_dir / "metrics.json", metrics)
        with (run_dir / "run.log").open("a", encoding="utf-8") as stream:
            stream.write("Gate stopped T2 data writes.\n")
            for item in gate_failures:
                stream.write(json.dumps(item, sort_keys=True) + "\n")
        (project / "docs" / "data_report.md").write_text(
            "# T2 data report\n\nQuestion: T2 stopped at a data eligibility gate; review `results/" + run_id + "/metrics.json` for exact counts before proceeding.\n\n" +
            "Gate failures:\n\n" + "\n".join(f"- `{json.dumps(item, sort_keys=True)}`" for item in gate_failures) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"status": "stopped_gate", "gate_failures": gate_failures, "metrics": str(run_dir / "metrics.json")}, indent=2))
        return 3

    # Persist only after every category passed eligibility, memory-chain and
    # request-constraint gates.
    split_root = data_root / "splits"
    pool_root = data_root / "pools"
    request_root = data_root / "requests"
    index_root = data_root / "indexes"
    chain_root = data_root / "chains"
    adaptive_root = data_root / "adaptive"
    for root in (split_root, pool_root, request_root, index_root, chain_root, adaptive_root):
        root.mkdir(parents=True, exist_ok=True)
    for category in CATEGORIES:
        item = pending[category]
        pq.write_table(split_table(item["draws"]), split_root / f"{category}.parquet", compression="zstd")
        flat_pools = [row for query_id in item["draws"]["construction"] + item["draws"]["dev"] + item["draws"]["test_pool"] for row in item["pools"][query_id]]
        pq.write_table(pa.Table.from_pylist(flat_pools), pool_root / f"{category}.parquet", compression="zstd")
        request_rows = item["requests"]
        pq.write_table(pa.Table.from_pylist(request_rows), request_root / f"{category}.parquet", compression="zstd")
        write_index(item["seller_index"], index_root / f"{category}_seller", category, "seller_text")
        write_index(item["catalog_index"], index_root / f"{category}_catalog", category, "catalog fields", "CGCR neutral renderer will be supplied in T7")
        jsonl(chain_root / f"{category}.jsonl", item["chains"])
        write_json(adaptive_root / f"{category}.json", {"seed": SEED, "query_ids": item["adaptive_ids"]})

    metrics["outputs"] = {
        "split_directory": "data/elsa/splits",
        "pool_directory": "data/elsa/pools",
        "request_directory": "data/elsa/requests",
        "index_directory": "data/elsa/indexes",
        "chain_directory": "data/elsa/chains",
        "adaptive_directory": "data/elsa/adaptive",
        "catalog_neutral_renderer_hook": "CGCR neutral rendering will be supplied in T7",
    }
    write_json(run_dir / "metrics.json", metrics)
    with (run_dir / "run.log").open("a", encoding="utf-8") as stream:
        stream.write("T2 data preparation completed; no model was run.\n")
        for category in CATEGORIES:
            stream.write(json.dumps({"category": category, **metrics["categories"][category]}, sort_keys=True) + "\n")
    (project / "docs" / "data_report.md").write_text(markdown_report(run_id, metrics, f"../results/{run_id}"), encoding="utf-8")
    print(json.dumps({"status": metrics["status"], "run_id": run_id, "categories": metrics["categories"], "report": "docs/data_report.md"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
