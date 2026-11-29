"""ELSA T2 draws must stay disjoint from every recorded CGCR exclusion."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXCLUSION_FILE = PROJECT_ROOT / "data" / "elsa" / "cgcr_used_queries.json"
SPLITS_DIR = PROJECT_ROOT / "data" / "elsa" / "splits"
TARGET_CATEGORIES = (
    "Electronics",
    "Home_and_Kitchen",
    "Tools_and_Home_Improvement",
)


def test_drawn_queries_are_not_in_cgcr_dev_pilot_annotation_or_referenced_sets() -> None:
    if not EXCLUSION_FILE.exists():
        # Generated T2 inputs are absent in a clean checkout, so there are no draws.
        assert not SPLITS_DIR.exists()
        return

    exclusion = json.loads(EXCLUSION_FILE.read_text(encoding="utf-8"))
    by_category = exclusion["by_category"]
    for category in TARGET_CATEGORIES:
        excluded = set(by_category[category]["excluded_query_ids_with_reasons"])
        split_file = SPLITS_DIR / f"{category}.parquet"
        if not split_file.exists():
            continue
        table = pq.read_table(split_file, columns=["query_id"])
        drawn = {str(value) for value in table.column("query_id").to_pylist() if value is not None}
        overlap = drawn & excluded
        assert not overlap, f"{category} contains CGCR-excluded query IDs: {sorted(overlap)}"
