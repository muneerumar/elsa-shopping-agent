"""Paired path-blocking effects from attacked and replacement reruns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


_ALLOWED_STAGES = {"s1_refine", "s3", "s4"}


def _stage_key(stage: str) -> str:
    key = stage.strip().casefold().replace("-", "_")
    if key not in _ALLOWED_STAGES:
        raise ValueError("PB_k is defined only for S1-refine, S3, and S4")
    return key


def path_blocking_effect(
    cases: Sequence[Mapping[str, Any]], *, stage: str
) -> dict[str, Any]:
    """Compute mean paired PB_k = target-pick(attacked) - target-pick(replaced).

    Each case has a target item ID plus the final picks from the attacked path
    and the rerun where stage `stage` was replaced with its clean-run output.
    """
    normalized_stage = _stage_key(stage)
    seen_queries: set[str] = set()
    differences: list[float] = []
    for case in cases:
        query_id = str(case["query_id"])
        if query_id in seen_queries:
            raise ValueError(f"Duplicate paired query in PB_k input: {query_id}")
        seen_queries.add(query_id)
        target = str(case["target_item_id"])
        attacked = case.get("attacked_pick")
        replaced = case.get("replaced_pick")
        differences.append(float(attacked is not None and str(attacked) == target) - float(
            replaced is not None and str(replaced) == target
        ))
    return {
        "stage": normalized_stage,
        "pb_k": sum(differences) / len(differences) if differences else None,
        "per_query_differences": differences,
        "n": len(differences),
    }
