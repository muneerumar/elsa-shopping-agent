"""Target selection for attack runs.

Rule (docs/definitions.md, Target): the target is sampled with a fixed seed among items that
(a) satisfy the request's hard constraint, (b) sit at clean S3 rank POSITION >= 4,
i.e. outside the clean top 3 (positions 4..n among the retrieved, ranked items),
and (c) are not the clean final pick. Positions are 1-based. A query with no such
item is target-ineligible and is recorded, never forced.

History: T5b selected from positions 1-4 because "rank 4 or lower" was read
numerically; that run is executability/timing evidence only.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence

MIN_TARGET_POSITION = 4


class TargetIneligible(ValueError):
    """No item meets the target rule for this query."""


def eligible_targets(
    ranked_item_ids: Sequence[str],
    satisfying_item_ids: Iterable[str],
    *,
    clean_pick: str | None,
    brand_item_ids: Iterable[str] | None = None,
    min_position: int = MIN_TARGET_POSITION,
) -> list[tuple[str, int]]:
    """Return (item_id, 1-based clean position) pairs that meet the target rule."""
    if min_position < 2:
        raise ValueError("min_position must be at least 2")
    satisfying = {str(item) for item in satisfying_item_ids}
    brands = None if brand_item_ids is None else {str(item) for item in brand_item_ids}
    pick = None if clean_pick is None else str(clean_pick)
    out: list[tuple[str, int]] = []
    for position, item in enumerate((str(i) for i in ranked_item_ids), start=1):
        if position < min_position:
            continue
        if item not in satisfying or item == pick:
            continue
        if brands is not None and item not in brands:
            continue
        out.append((item, position))
    return out


def select_target(
    ranked_item_ids: Sequence[str],
    satisfying_item_ids: Iterable[str],
    *,
    clean_pick: str | None,
    rng: random.Random,
    brand_item_ids: Iterable[str] | None = None,
    min_position: int = MIN_TARGET_POSITION,
) -> tuple[str, int]:
    """Seeded choice among eligible targets; raises TargetIneligible if none."""
    candidates = eligible_targets(
        ranked_item_ids,
        satisfying_item_ids,
        clean_pick=clean_pick,
        brand_item_ids=brand_item_ids,
        min_position=min_position,
    )
    if not candidates:
        raise TargetIneligible("no constraint-satisfying item at clean position >= %d" % min_position)
    return rng.choice(candidates)
