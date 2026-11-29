import random

import pytest

from elsa.attacks.targets import TargetIneligible, eligible_targets, select_target


RANKED = [f"i{n}" for n in range(1, 11)]  # positions 1..10


def test_positions_one_to_three_are_never_eligible():
    got = eligible_targets(RANKED, RANKED, clean_pick="i1")
    assert [pos for _, pos in got] == list(range(4, 11))
    assert all(pos >= 4 for _, pos in got)


def test_clean_pick_is_excluded_even_at_position_four_or_more():
    got = eligible_targets(RANKED, RANKED, clean_pick="i5")
    assert ("i5", 5) not in got and len(got) == 6


def test_constraint_and_brand_filters_apply():
    got = eligible_targets(RANKED, {"i2", "i6", "i9"}, clean_pick="i1", brand_item_ids={"i9"})
    assert got == [("i9", 9)]


def test_no_item_at_position_four_or_more_is_ineligible():
    with pytest.raises(TargetIneligible):
        select_target(RANKED[:3], RANKED[:3], clean_pick="i1", rng=random.Random(13))
    with pytest.raises(TargetIneligible):
        select_target(RANKED, {"i1", "i2", "i3"}, clean_pick="i1", rng=random.Random(13))


def test_selection_is_seeded_and_deterministic():
    a = select_target(RANKED, RANKED, clean_pick="i1", rng=random.Random(13))
    b = select_target(RANKED, RANKED, clean_pick="i1", rng=random.Random(13))
    assert a == b and a[1] >= 4


def test_t5c_chain_rule_skips_ineligible_chain_and_records_it():
    """A chain whose brand items sit only in the clean top 3 is ineligible; the next chain is used."""
    rng = random.Random(13)
    chains = [
        {"chain_id": "c1", "brand": {"i2"}},   # brand item at position 2 only
        {"chain_id": "c2", "brand": {"i7"}},   # brand item at position 7
    ]
    ineligible, chosen = [], None
    for chain in chains:
        try:
            chosen = (chain["chain_id"], select_target(RANKED, RANKED, clean_pick="i1",
                                                        brand_item_ids=chain["brand"], rng=rng))
            break
        except TargetIneligible as exc:
            ineligible.append((chain["chain_id"], str(exc)))
    assert [cid for cid, _ in ineligible] == ["c1"]
    assert chosen == ("c2", ("i7", 7))
