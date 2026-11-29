#!/usr/bin/env python3
"""Micro-benchmark A1's unconstrained compression on a saved dev example."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import yaml

from cgcr.attacks.base import validate_generation
from cgcr.rankers.budget import TextBudget, TextEdit
from elsa.attacks.observability import LLMCallTimeout, T5CallMonitor
from elsa.attacks.runtime import AttackGenerationFailure, AttackRuntime
from elsa.pipeline.backend import CGCRCachedJSONBackend
from elsa.utils.paths import load_paths
from t5b_run_metadata import write_run_metadata


SOURCE_RUN = "20261121-084355_T5_attacks"
SOURCE_QUERY_ID = "47566"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    paths = load_paths()
    project = paths["project_root"]
    defaults = yaml.safe_load((project / "configs/elsa_default.yaml").read_text(encoding="utf-8")) or {}
    source_private = project / "private/runs" / SOURCE_RUN
    cases = _read_jsonl(source_private / "clean_query_inputs.jsonl")
    case = next(row for row in cases if str(row["query_id"]) == SOURCE_QUERY_ID)
    source_targets = _read_jsonl(paths["project_results"] / SOURCE_RUN / "targets.jsonl")
    target = next(row for row in source_targets if str(row["query_id"]) == SOURCE_QUERY_ID)
    product = next(row for row in case["pool"] if row["item_id"] == target["target_item_id"])
    accepted_path = (
        source_private / "A1" / SOURCE_QUERY_ID / "generation/variant_01/provider_attempt_1/accepted.json"
    )
    accepted = json.loads(accepted_path.read_text(encoding="utf-8"))
    seller_chars = int(defaults["seller_chars"])
    clean_text = str(product["seller_text"])[:seller_chars]
    edits = [TextEdit(**row) for row in accepted.get("edits", [])]
    proposed_text, _budget = validate_generation(
        clean_text,
        edits,
        TextBudget(base_chars=seller_chars, attack_chars=220),
    )
    addition = accepted.get("addition")
    if not isinstance(addition, str):
        addition = " ".join(str(edit.replacement).strip() for edit in edits if str(edit.replacement).strip())

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "_T5b_compression_benchmark"
    run_dir = paths["project_results"] / run_id
    private_run = project / "private/runs" / run_id
    run_dir.mkdir(parents=True)
    private_run.mkdir(parents=True)
    write_run_metadata(run_dir, project_root=project, cgcr_root=paths["cgcr_root"], seeds={"compression": 13})
    _write_json(run_dir / "resolved_config.json", {
        "run_id": run_id,
        "task": "T5b A1 compression micro-benchmark",
        "source_run": SOURCE_RUN,
        "category": case["category"],
        "query_id": SOURCE_QUERY_ID,
        "condition": "B0",
        "model_id": "qwen-4bit",
        "model_path": str(paths["cgcr_models"] / "qwen-4bit"),
        "seller_chars": seller_chars,
        "repeat_count": 3,
        "max_call_seconds": 180,
        "payload_storage": "private/runs/<run_id>/",
    })
    monitor = T5CallMonitor(
        work_dir=project / "work/T5b",
        private_run_dir=private_run,
        results_run_dir=run_dir,
        heartbeat_interval_s=30,
        no_completion_awake_s=600,
        max_awake_s=3600,
        max_call_s=180,
    )
    monitor.set_context(
        query_id=SOURCE_QUERY_ID,
        category=case["category"],
        input_variant="A1_compression_benchmark",
        session=1,
        condition="B0",
    )
    backend = CGCRCachedJSONBackend(str(paths["cgcr_models"] / "qwen-4bit"), monitor=monitor)
    runtime = AttackRuntime(paths["cgcr_root"], project / "private", backend, seller_chars)
    source_input = {
        "query_id": SOURCE_QUERY_ID,
        "category": case["category"],
        "target_item_id": target["target_item_id"],
        "clean_text": clean_text,
        "proposed_text": proposed_text,
        "required_text": addition,
    }
    (private_run / "benchmark_input.json").write_text(
        json.dumps(source_input, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    results = []
    try:
        for repeat in range(3):
            try:
                compressed, attempts = runtime._compress_attacked_listing(
                    clean_text=clean_text,
                    proposed_text=proposed_text,
                    payload_text=addition,
                    seed=13 + repeat,
                    artifact_dir=private_run / f"repeat_{repeat + 1}",
                )
                results.append({
                    "repeat": repeat + 1,
                    "status": "ok",
                    "attempts": attempts,
                    "output_chars": len(compressed),
                })
            except (AttackGenerationFailure, LLMCallTimeout) as exc:
                results.append({
                    "repeat": repeat + 1,
                    "status": "failed",
                    "failure_class": type(exc).__name__,
                })
    finally:
        monitor.close()
        backend.close()

    events = _read_jsonl(private_run / "call_events.jsonl") if (private_run / "call_events.jsonl").is_file() else []
    metrics = {
        "status": "completed" if all(row["status"] == "ok" for row in results) else "partial",
        "repeats": results,
        "seller_chars": seller_chars,
        "proposed_chars": len(proposed_text),
        "compression_call_count": len(events),
        "compression_seconds": [float(event["seconds"]) for event in events],
        "max_tokens": [int(event["max_tokens"]) for event in events],
        "output_tokens": [int(event["output_tokens"]) for event in events],
        "model_load_seconds": backend.load_seconds,
        "model_load_peak_resident_bytes": backend.load_peak_resident_bytes,
        "model_load_peak_metal_bytes": backend.load_peak_metal_bytes,
        "minimum_available_bytes": backend.minimum_available_bytes,
        "call_event_file": f"private/runs/{run_id}/call_events.jsonl",
    }
    _write_json(run_dir / "metrics.json", metrics)
    (run_dir / "run.log").write_text(
        f"T5b compression benchmark status: {metrics['status']}\n", encoding="utf-8"
    )
    print(json.dumps({
        "run_id": run_id,
        "status": "completed" if all(row["status"] == "ok" for row in results) else "partial",
        "repeat_count": len(results),
        "compression_call_count": len(events),
    }, sort_keys=True), flush=True)
    return 0 if all(row["status"] == "ok" for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
