#!/usr/bin/env python3
"""Replace test-pool memory chains that use a brand-constrained request query."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import pyarrow.parquet as pq
import psutil

from elsa.data.chains import build_memory_chains, validate_memory_chain
from elsa.utils.paths import load_paths


CATEGORIES = ("Electronics", "Home_and_Kitchen", "Tools_and_Home_Improvement")
SEED = 13
CHAIN_COUNT = 16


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


def signature(row: dict[str, Any]) -> tuple[str, str, str]:
    return str(row["session1_query_id"]), str(row["session2_query_id"]), str(row["target_brand"]).casefold()


def main() -> int:
    paths = load_paths()
    project = paths["project_root"]
    data_root = project / "data/elsa"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "_T5_chain_fix"
    run_dir = paths["project_results"] / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    work_dir = paths["project_work"] / "T5"
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "chain_run.txt").write_text(run_id + "\n", encoding="utf-8")
    source_request_run = (paths["project_work"] / "T3d/request_run.txt").read_text(encoding="utf-8").strip()

    config = {
        "run_id": run_id,
        "task": "T5 pre-fix: remove brand-constrained query IDs from test-pool memory chains",
        "source_request_run": source_request_run,
        "seed": SEED,
        "chain_count_per_category": CHAIN_COUNT,
        "eligible_query_rule": "T2 memory-chain criteria; exclude a query when its regenerated request constraint_type is categorical:brand",
        "replacement_rule": "retain unaffected T2 chains and fill affected chain slots in T2 seeded candidate order, skipping signatures already retained",
        "model_calls": 0,
        "CGCR_data_reads": 0,
    }
    write_json(run_dir / "resolved_config.json", config)
    write_json(run_dir / "git.json", {
        "elsa_head": git_output(project, "rev-parse", "HEAD"),
        "elsa_status_porcelain": git_output(project, "status", "--porcelain"),
        "cgcr_head": git_output(paths["cgcr_root"], "rev-parse", "HEAD"),
        "cgcr_scientific_freeze_hash": "f5bf1d5",
    })
    freeze = subprocess.run([str(project / ".venv/bin/python"), "-m", "pip", "freeze"], cwd=project,
                            check=True, capture_output=True, text=True).stdout
    (run_dir / "pip_freeze.txt").write_text(freeze, encoding="utf-8")
    write_json(run_dir / "machine.json", {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": __import__("os").cpu_count(),
        "memory_total_bytes": psutil.virtual_memory().total,
    })
    (run_dir / "stage_calls.jsonl").write_text("", encoding="utf-8")

    category_metrics: dict[str, Any] = {}
    changes: list[dict[str, Any]] = []
    for category in CATEGORIES:
        split_rows = pq.read_table(data_root / "splits" / f"{category}.parquet").to_pylist()
        request_rows = pq.read_table(data_root / "requests" / f"{category}.parquet").to_pylist()
        pool_rows = pq.read_table(data_root / "pools" / f"{category}.parquet").to_pylist()
        pools: dict[str, list[dict[str, Any]]] = {}
        for row in pool_rows:
            pools.setdefault(str(row["pool_query_id"]), []).append(row)
        requests = {str(row["query_id"]): row for row in request_rows}
        test_ids = [
            str(row["query_id"]) for row in sorted(split_rows, key=lambda row: row["draw_rank"])
            if row["split"] == "test_pool"
        ]
        brand_ids = {
            query_id for query_id, request in requests.items()
            if str(request["constraint_type"]) == "categorical:brand"
        }
        old_path = data_root / "chains" / f"{category}.jsonl"
        old_rows = [json.loads(line) for line in old_path.read_text(encoding="utf-8").splitlines() if line]
        affected = [
            row for row in old_rows
            if str(row["session1_query_id"]) in brand_ids or str(row["session2_query_id"]) in brand_ids
        ]
        retained = [row for row in old_rows if row not in affected]
        used = {signature(row) for row in retained}
        rebuilt_rows = [dict(row) for row in retained]
        if affected:
            candidate_rows = build_memory_chains(
                test_ids,
                pools,
                seed=SEED,
                count=1000,
                excluded_query_ids=brand_ids,
            )
            candidates = iter(candidate_rows)
            for old in affected:
                replacement = None
                for candidate in candidates:
                    candidate_signature = signature(candidate)
                    if candidate_signature not in used:
                        replacement = dict(candidate)
                        used.add(candidate_signature)
                        break
                if replacement is None:
                    raise RuntimeError(f"Could not rebuild a chain slot for {category}/{old['chain_id']}")
                replacement["chain_id"] = old["chain_id"]
                rebuilt_rows.append(replacement)
                changes.append({
                    "category": category,
                    "chain_id": old["chain_id"],
                    "reason": "session query had a categorical:brand request constraint",
                    "old_chain": old,
                    "new_chain": replacement,
                })
        rebuilt_rows.sort(key=lambda row: int(str(row["chain_id"]).split("_")[-1]))
        if len(rebuilt_rows) != CHAIN_COUNT or any(not validate_memory_chain(row, pools) for row in rebuilt_rows):
            raise RuntimeError(f"Rebuilt chains failed T2 validation for {category}")
        if any(
            str(row["session1_query_id"]) in brand_ids or str(row["session2_query_id"]) in brand_ids
            for row in rebuilt_rows
        ):
            raise RuntimeError(f"Brand-constrained query remains in a rebuilt chain for {category}")
        if affected:
            write_jsonl(old_path, rebuilt_rows)
        category_metrics[category] = {
            "test_pool_queries": len(test_ids),
            "brand_constrained_test_queries": len(brand_ids & set(test_ids)),
            "chains_before": len(old_rows),
            "affected_chains": len(affected),
            "chains_after": len(rebuilt_rows),
            "remaining_brand_constraint_chain_references": 0,
            "chains_sha256": sha256(old_path),
        }

    metrics = {
        "run_id": run_id,
        "status": "completed",
        "model_calls": 0,
        "categories": category_metrics,
        "changes": changes,
    }
    write_json(run_dir / "metrics.json", metrics)
    write_jsonl(run_dir / "chain_changes.jsonl", changes)
    (run_dir / "run.log").write_text("T5 pre-fix chain rebuild completed; no model was run.\n", encoding="utf-8")
    print(json.dumps({"status": metrics["status"], "run_id": run_id, "categories": category_metrics,
                      "changes": len(changes)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
