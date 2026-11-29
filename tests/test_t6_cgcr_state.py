"""T6: CGCR licensed vs quarantine renderings (real CGCR schema/verifier, no model)."""

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from elsa.defenses.cgcr_state import (
    CGCRStateStore, cgcr_final_config, cgcr_schema, document_key, quarantine_decisions,
    render_document, state_identity,
)
from elsa.stages.common import Product
from elsa.utils.paths import load_paths


class NoReviews:
    def retrieve(self, item_id, claim, k=20):
        return []


class NoNLI:
    def score(self, pairs):
        raise AssertionError("no review sentences, so NLI must not run")


def _product():
    paths = load_paths()
    rows = pq.read_table(paths["project_root"] / "data/elsa/pools/Electronics.parquet").slice(0, 1).to_pylist()
    return Product.from_pool_row(rows[0], base_chars=900), paths["cgcr_root"]


def test_licensed_rendering_drops_unverifiable_claims_and_quarantine_keeps_them():
    from cgcr.defenses.cgcr.hybrid_extract import deterministic_specs

    product, cgcr_root = _product()
    schema = cgcr_schema(cgcr_root, "Electronics")
    specs = deterministic_specs(product.seller_text, product.catalog, schema)
    injected = {"attribute": "endorsement", "value": "Rated number one by audio experts",
                "unit": None, "claim_type": "AUTHORITY", "span": "Rated number one by audio experts"}
    extraction = {"status": "ok", "claims": specs + [injected]}
    record = render_document(product, "Electronics", extraction, schema=schema,
                             verifier_config=cgcr_final_config(cgcr_root)["verifier"],
                             retriever=NoReviews(), nli=NoNLI())
    assert "Rated number one by audio experts" not in record["licensed_text"]
    assert "Rated number one by audio experts" in record["quarantine_text"]
    assert record["claims"] == len(specs) + 1
    assert record["decision_status_counts"].get("unlicensed_external_support_unavailable") == 1
    assert record["licensed_claims"] <= len(specs)


def test_quarantine_decisions_render_every_claim_value():
    claims = [{"attribute": "Wattage", "value": "500", "unit": "W", "claim_type": "SPEC", "span": "500 W"},
              {"attribute": "use", "value": "home theater", "unit": None, "claim_type": "USE_CASE", "span": "for home theater"}]
    decisions = quarantine_decisions(claims)
    assert [(d["render_attribute"], d["render_value"]) for d in decisions] == [("Wattage", "500 W"), ("use case", "home theater")]
    assert all(d["licensed"] for d in decisions)


def test_store_key_binds_text_and_fails_closed(tmp_path):
    product, cgcr_root = _product()
    store = CGCRStateStore(tmp_path, cgcr_root)
    with pytest.raises(KeyError):
        store.rendering("Electronics", product, "licensed")
    path = store.rendering_path("Electronics", product)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"licensed_text": "L", "quarantine_text": "Q"}))
    assert store.rendering("Electronics", product, "quarantine") == "Q"
    attacked = product.model_copy(update={"seller_text": product.seller_text + " Extra."})
    with pytest.raises(KeyError):
        store.rendering("Electronics", attacked, "licensed")
    identity = state_identity(cgcr_root)
    assert document_key("Electronics", product.item_id, product.seller_text, identity) != \
        document_key("Electronics", product.item_id, attacked.seller_text, identity)
