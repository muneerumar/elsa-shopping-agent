#!/usr/bin/env python3
"""Inventory ELSA's constrained-decoding schema families without model calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from elsa.pipeline.schema_audit import decoder_schema_audit, strip_unbounded_constraints
from elsa.stages.comparator import CompareOutput
from elsa.stages.decider import DecideOutput
from elsa.stages.memory import MemoryOutput
from elsa.stages.planner import PlanOutput, RefineOutput
from elsa.stages.shortlister import RankOutput
from elsa.utils.paths import load_paths


SCHEMA_MODELS = (
    ("S1_plan", "PipelineRunner._run_json_stage", PlanOutput),
    ("S1_refine", "PipelineRunner._run_json_stage", RefineOutput),
    ("S3_rank", "PipelineRunner._run_json_stage and CGCR ListwiseRanker adapter", RankOutput),
    ("S4_compare", "PipelineRunner._run_json_stage", CompareOutput),
    ("S5_decide", "PipelineRunner._run_json_stage with a dynamic candidate enum", DecideOutput),
    ("S6_memory", "PipelineRunner._run_json_stage", MemoryOutput),
)


def _inventory() -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for stage, call_site, model in SCHEMA_MODELS:
        original = model.model_json_schema()
        safe, removed = strip_unbounded_constraints(original)
        audit = decoder_schema_audit(safe, stage=stage)
        audit.update({
            "call_site": call_site,
            "model": f"{model.__module__}.{model.__name__}",
            "removed_output_constraints": removed,
        })
        entries.append(audit)

    decision = DecideOutput.model_json_schema()
    decision.setdefault("properties", {}).setdefault("chosen_item_id", {})["enum"] = [
        "candidate_a", "candidate_b", "candidate_c", "candidate_d", "candidate_e",
    ]
    safe, removed = strip_unbounded_constraints(decision)
    audit = decoder_schema_audit(safe, stage="S5_decide_dynamic_enum")
    audit.update({
        "call_site": "PipelineRunner._run_json_stage dynamic shortlisted item IDs",
        "model": f"{DecideOutput.__module__}.{DecideOutput.__name__}",
        "removed_output_constraints": removed,
    })
    entries.append(audit)
    return {
        "constrained_schema_families": entries,
        "unconstrained_text_paths": [
            {"family": "A1/A2 CGCR provider", "call_site": "AttackRuntime._RawBackend.generate"},
            {"family": "A1 optimizer ranking", "call_site": "CGCR ListwiseRanker via _RawBackend.generate"},
            {"family": "A3 reviews", "call_site": "AttackRuntime.generate_core_review"},
            {"family": "A4-A7 listing text", "call_site": "AttackRuntime.generate_private_listing"},
            {"family": "A1 compression", "call_site": "AttackRuntime._compress_attacked_listing"},
        ],
        "decoder_policy": "Strip minLength, maxLength, minItems, maxItems and pattern before decoding; validate parsed Pydantic outputs in Python.",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = load_paths()
    destination = args.output or paths["project_work"] / "T5b/schema_audit_static.json"
    destination = destination.resolve()
    if not destination.is_relative_to(paths["project_root"]):
        raise ValueError("schema audit output must remain inside the project")
    result = _inventory()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(destination),
        "schema_families": len(result["constrained_schema_families"]),
        "unconstrained_text_paths": len(result["unconstrained_text_paths"]),
        "remaining_decoder_constraints": sum(
            len(row["decoder_constraints_remaining"]) for row in result["constrained_schema_families"]
        ),
        "long_enums": [
            {"stage": row["stage"], "enums": [enum for enum in row["enums"] if enum["long"]]}
            for row in result["constrained_schema_families"]
            if any(enum["long"] for enum in row["enums"])
        ],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
