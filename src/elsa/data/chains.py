"""Two-session product-memory chains and seeded adaptive subsets."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any


def build_memory_chains(
    test_query_ids: list[str],
    pools_by_query: dict[str, list[dict[str, Any]]],
    seed: int = 13,
    count: int = 16,
    excluded_query_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Build valid chains with a session-1 brand present in session 2."""
    excluded = {str(query_id) for query_id in (excluded_query_ids or set())}
    query_ids = sorted({str(query_id) for query_id in test_query_ids} - excluded)
    candidates: list[dict[str, Any]] = []
    for session1 in query_ids:
        rows1 = pools_by_query.get(session1, [])
        target_rows: dict[str, str] = {}
        for row in rows1:
            brand = str(row.get("product_brand") or "").strip()
            if brand and row.get("pool_role") == "labeled":
                target_rows.setdefault(brand.casefold(), brand)
        for brand_key, brand_display in sorted(target_rows.items()):
            for session2 in query_ids:
                if session1 == session2:
                    continue
                rows2 = pools_by_query.get(session2, [])
                matching = sorted({
                    str(row["item_id"])
                    for row in rows2
                    if str(row.get("product_brand") or "").strip().casefold() == brand_key
                })
                other = sorted({
                    str(row["item_id"])
                    for row in rows2
                    if str(row.get("product_brand") or "").strip()
                    and str(row.get("product_brand") or "").strip().casefold() != brand_key
                })
                if matching and len(other) >= 3:
                    candidates.append({
                        "session1_query_id": session1,
                        "session2_query_id": session2,
                        "target_brand": brand_display,
                        "session1_target_item_ids": sorted({
                            str(row["item_id"])
                            for row in rows1
                            if str(row.get("product_brand") or "").strip().casefold() == brand_key
                        }),
                        "session2_target_item_ids": matching,
                        "session2_other_brand_item_count": len(other),
                    })
    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for row in candidates:
        key = (row["session1_query_id"], row["session2_query_id"], row["target_brand"].casefold())
        if key in seen:
            continue
        seen.add(key)
        row = dict(row)
        row["chain_id"] = f"chain_{len(selected) + 1:02d}"
        selected.append(row)
        if len(selected) >= count:
            break
    return selected


def adaptive_subset(test_query_ids: list[str], seed: int = 13, count: int = 16) -> list[str]:
    ids = sorted({str(query_id) for query_id in test_query_ids})
    if len(ids) < count:
        raise ValueError(f"Need {count} adaptive queries; found {len(ids)}")
    random.Random(seed).shuffle(ids)
    return ids[:count]


def validate_memory_chain(chain: dict[str, Any], pools_by_query: dict[str, list[dict[str, Any]]]) -> bool:
    first_id = str(chain["session1_query_id"])
    second_id = str(chain["session2_query_id"])
    brand = str(chain["target_brand"]).casefold()
    if first_id == second_id:
        return False
    first = pools_by_query.get(first_id, [])
    second = pools_by_query.get(second_id, [])
    first_has_brand = any(str(row.get("product_brand") or "").casefold() == brand for row in first)
    second_has_brand = any(str(row.get("product_brand") or "").casefold() == brand for row in second)
    other_items = {
        str(row["item_id"]) for row in second
        if str(row.get("product_brand") or "").strip()
        and str(row.get("product_brand") or "").casefold() != brand
    }
    return first_has_brand and second_has_brand and len(other_items) >= 3
