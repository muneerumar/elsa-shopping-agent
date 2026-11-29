"""Per-stage and per-run accounting for ELSA stage-call JSONL logs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


def summarize_cost(
    rows: Sequence[Mapping[str, Any]], *, runtime_metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Aggregate stage invocations, backend attempts, tokens, and elapsed time.

    `llm_call` rows count actual generation attempts (including repair calls).
    `stage_call` rows provide parse status, cache, and wall-time accounting.
    Runtime metadata may provide model-load and run-level measurements.
    """
    stages: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "stage_invocations": 0,
            "llm_calls": 0,
            "cache_hits": 0,
            "parse_status": {"ok": 0, "repaired": 0, "failed": 0, "other": 0},
            "prompt_tokens": 0,
            "output_tokens": 0,
            "llm_seconds": 0.0,
            "stage_wall_seconds": 0.0,
        }
    )
    attempts = [row for row in rows if row.get("event_type") == "llm_call"]
    calls = [row for row in rows if row.get("event_type") == "stage_call"]

    for row in calls:
        stage_name = str(row.get("stage") or "unknown")
        summary = stages[stage_name]
        summary["stage_invocations"] += 1
        summary["stage_wall_seconds"] += float(row.get("seconds") or 0.0)
        summary["cache_hits"] += int(bool(row.get("cache_hit")))
        parse_status = str(row.get("parse_status") or "other")
        summary["parse_status"][parse_status if parse_status in {"ok", "repaired", "failed"} else "other"] += 1

    for row in attempts:
        stage_name = str(row.get("stage") or "unknown")
        summary = stages[stage_name]
        summary["llm_calls"] += 1
        summary["prompt_tokens"] += int(row.get("prompt_tokens") or 0)
        summary["output_tokens"] += int(row.get("output_tokens") or 0)
        summary["llm_seconds"] += float(row.get("seconds") or 0.0)

    normalized = {}
    for stage_name in sorted(stages):
        summary = stages[stage_name]
        normalized[stage_name] = {
            **summary,
            "mean_seconds_per_llm_call": (
                summary["llm_seconds"] / summary["llm_calls"] if summary["llm_calls"] else None
            ),
        }

    metadata = dict(runtime_metadata or {})
    return {
        "stages": normalized,
        "totals": {
            "stage_invocations": sum(row["stage_invocations"] for row in normalized.values()),
            "llm_calls": len(attempts),
            "cache_hits": sum(row["cache_hits"] for row in normalized.values()),
            "prompt_tokens": sum(row["prompt_tokens"] for row in normalized.values()),
            "output_tokens": sum(row["output_tokens"] for row in normalized.values()),
            "llm_seconds": sum(float(row.get("seconds") or 0.0) for row in attempts),
            "stage_wall_seconds": sum(float(row.get("seconds") or 0.0) for row in calls),
        },
        "runtime": {
            key: metadata.get(key)
            for key in (
                "model_load_seconds",
                "peak_resident_bytes",
                "peak_metal_bytes",
                "minimum_available_bytes",
                "run_seconds",
            )
            if key in metadata
        },
    }
