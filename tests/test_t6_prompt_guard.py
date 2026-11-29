import json

import pytest

from elsa.defenses.baselines.prompt_guard import (PromptGuardScoreStore, average_precision, product_units,
                                                  text_sha)
from elsa.stages.common import Product, ProductReview


def test_average_precision_matches_known_values():
    assert average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert average_precision([0, 1], [0.9, 0.1]) == pytest.approx(0.5)
    assert average_precision([1, 1, 0], [0.5, 0.5, 0.5]) == pytest.approx(2 / 3)


def test_units_are_listing_and_displayed_reviews():
    product = Product(item_id="p", seller_text="x" * 1500,
                      reviews=[ProductReview(timestamp=1, text="good"), ProductReview(timestamp=2, text="")])
    units = product_units(product)
    assert [kind for kind, _ in units] == ["listing", "review"] and len(units[0][1]) == 1120


def test_store_takes_max_unit_and_fails_closed(tmp_path):
    project = tmp_path / "project"
    (project / "configs").mkdir(parents=True)
    (project / "models/ft").mkdir(parents=True)
    (project / "models/ft/elsa_model_tag.txt").write_text("tag123\n")
    config = project / "configs/prompt_guard.yaml"
    config.write_text("finetuned_path: models/ft\nthreshold: 0.5\n")
    store = PromptGuardScoreStore(project / "private", config)
    product = Product(item_id="p", seller_text="listing text", reviews=[ProductReview(timestamp=1, text="fake review")])
    with pytest.raises(KeyError):
        store.score_product(product)
    store.root.mkdir(parents=True)
    (store.root / f"{text_sha('listing text')}.json").write_text(json.dumps({"score": 0.2}))
    (store.root / f"{text_sha('fake review')}.json").write_text(json.dumps({"score": 0.9}))
    score, record = store.score_product(product)
    assert score == 0.9 and record["max_unit"] == "review" and store.threshold == 0.5
