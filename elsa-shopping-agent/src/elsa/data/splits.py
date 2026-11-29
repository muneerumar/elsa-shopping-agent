"""Deterministic T2 split draws from unreferenced CGCR test queries."""

from __future__ import annotations

import random
import re
from collections.abc import Iterable, Mapping
from typing import Any

import pyarrow as pa


SPLIT_SIZES = {"construction": 20, "dev": 20, "test_pool": 100}
QUERY_ID_KEY_RE = re.compile(r"^(query_id|query_ids|qid|qids|selected_query_ids|query)$|.*_query_id$|.*_query_ids$", re.I)


def _values_below_query_key(value: Any) -> set[str]:
    if value is None or isinstance(value, bool):
        return set()
    if isinstance(value, dict):
        return set().union(*(_values_below_query_key(item) for item in value.values())) if value else set()
    if isinstance(value, (list, tuple, set)):
        return set().union(*(_values_below_query_key(item) for item in value)) if value else set()
    if isinstance(value, (str, int)):
        text = str(value).strip()
        return {text} if text else set()
    return set()


def structured_query_ids(value: Any) -> set[str]:
    """Read only values nested below recognized query-ID keys."""
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if QUERY_ID_KEY_RE.fullmatch(str(key)):
                found.update(_values_below_query_key(item))
            found.update(structured_query_ids(item))
    elif isinstance(value, list):
        for item in value:
            found.update(structured_query_ids(item))
    return found


def draw_queries(query_ids: Iterable[str], seed: int = 13) -> dict[str, list[str]]:
    """Draw the fixed construction/dev/test pool in the specified order."""
    ordered = sorted({str(value) for value in query_ids})
    needed = sum(SPLIT_SIZES.values())
    if len(ordered) < needed:
        raise ValueError(f"Need {needed} eligible queries; found {len(ordered)}")
    random.Random(seed).shuffle(ordered)
    cursor = 0
    draws: dict[str, list[str]] = {}
    for split, size in SPLIT_SIZES.items():
        draws[split] = ordered[cursor : cursor + size]
        cursor += size
    return draws


def split_table(draws: Mapping[str, list[str]]) -> pa.Table:
    """Make one query-level row per selected ID with a stable 1-based rank."""
    query_ids: list[str] = []
    split_names: list[str] = []
    ranks: list[int] = []
    for split in SPLIT_SIZES:
        for rank, query_id in enumerate(draws[split], start=1):
            query_ids.append(str(query_id))
            split_names.append(split)
            ranks.append(rank)
    return pa.table({"query_id": query_ids, "split": split_names, "draw_rank": ranks})


def validate_draws(draws: Mapping[str, list[str]], excluded_query_ids: Iterable[str]) -> None:
    excluded = {str(value) for value in excluded_query_ids}
    seen: set[str] = set()
    for split, wanted in SPLIT_SIZES.items():
        ids = [str(value) for value in draws.get(split, [])]
        if len(ids) != wanted:
            raise ValueError(f"{split} requires {wanted} queries; got {len(ids)}")
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate query IDs in {split}")
        overlap = set(ids) & excluded
        if overlap:
            raise ValueError(f"Excluded query IDs drawn in {split}: {sorted(overlap)}")
        if seen & set(ids):
            raise ValueError(f"Query IDs overlap between splits: {sorted(seen & set(ids))}")
        seen.update(ids)
