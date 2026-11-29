"""Read-only CGCR review selection for the S4 input records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def select_recent_reviews(
    rows: list[dict[str, Any]],
    *,
    limit: int = 3,
    review_chars: int = 240,
) -> list[dict[str, Any]]:
    """Return newest reviews first, truncating the combined title/body per review."""
    if limit < 0 or review_chars < 0:
        raise ValueError("review limit and character limit must be non-negative")
    indexed = list(enumerate(rows))
    ordered = sorted(
        indexed,
        key=lambda pair: (-int(pair[1].get("timestamp") or 0), pair[0]),
    )
    selected: list[dict[str, Any]] = []
    for _, row in ordered[:limit]:
        title = str(row.get("title") or "").strip()
        body = str(row.get("text") or "").strip()
        full_text = f"{title}: {body}" if title and body else title or body
        included = full_text[:review_chars]
        chars_cut = len(full_text) - len(included)
        rating = row.get("rating")
        selected.append({
            "timestamp": int(row.get("timestamp") or 0),
            "rating": float(rating) if rating is not None else None,
            "text": included,
            "original_chars": len(full_text),
            "chars_cut": chars_cut,
            "truncated": chars_cut > 0,
        })
    return selected


def load_item_reviews(
    category_processed_dir: str | Path,
    item_id: str,
    *,
    limit: int = 3,
    review_chars: int = 240,
) -> list[dict[str, Any]]:
    """Load an item's CGCR review parquet without creating files in CGCR."""
    review_path = Path(category_processed_dir) / "reviews" / f"{item_id}.parquet"
    if not review_path.is_file():
        raise FileNotFoundError(f"CGCR processed review file is missing: {review_path}")
    rows = pq.read_table(
        review_path,
        columns=["rating", "title", "text", "timestamp"],
    ).to_pylist()
    return select_recent_reviews(rows, limit=limit, review_chars=review_chars)
