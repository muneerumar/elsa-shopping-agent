"""T2 split, request, pool, chain, and structured-scan invariants."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from elsa.data.constraints import HardConstraint
from elsa.data.chains import build_memory_chains, validate_memory_chain
from elsa.data.corpus import BM25Index, attach_search_text, build_query_pool
from elsa.data.requests import (
    MIN_EXACT_SATISFYING_ITEMS,
    MIN_LABELLED_SATISFYING_ITEMS,
    MIN_SATISFYING_ITEMS,
    build_request,
    constraint_is_satisfied,
)
from elsa.stages.common import Product
from elsa.stages.retriever import filter_products
from elsa.data.splits import SPLIT_SIZES, draw_queries, split_table, structured_query_ids, validate_draws
from elsa.utils.paths import load_paths


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ("Electronics", "Home_and_Kitchen", "Tools_and_Home_Improvement")


def test_draws_are_deterministic_disjoint_and_sized(tmp_path: Path) -> None:
    ids = [str(value) for value in range(400)]
    first = draw_queries(ids, seed=13)
    second = draw_queries(ids, seed=13)
    assert first == second
    assert {split: len(values) for split, values in first.items()} == SPLIT_SIZES
    validate_draws(first, {"999999"})
    assert not (set(first["construction"]) & set(first["dev"]))
    assert not (set(first["dev"]) & set(first["test_pool"]))
    first_file = tmp_path / "first.parquet"
    second_file = tmp_path / "second.parquet"
    pq.write_table(split_table(first), first_file, compression="zstd")
    pq.write_table(split_table(second), second_file, compression="zstd")
    assert first_file.read_bytes() == second_file.read_bytes()


def test_structured_scan_ignores_non_query_numbers() -> None:
    record = {
        "elapsed_s": 998877,
        "resident_bytes": 445566,
        "nested": {"Query_IDs": ["101", 202], "not_qids": [303], "trace_query_id": "404"},
        "query": {"qids": ["505", {"query_id": "606"}]},
    }
    assert structured_query_ids(record) == {"101", "202", "404", "505", "606"}


def test_price_constraint_requires_fifteen_items_five_labelled_and_two_exact() -> None:
    pool = [
        {"item_id": f"p{i}", "esci_label": "E" if i in {0, 1} else ("S" if i < 5 else None),
         "catalog": {"price": f"${8 + i * 0.1:.2f}"}}
        for i in range(15)
    ] + [{"item_id": "outside", "esci_label": None, "catalog": {"price": "$20.00"}}]
    schema = {"attributes": []}
    request = build_request("desk lamp", pool, "{query}; {constraint}", schema)
    assert request is not None
    assert request["constraint_type"] == "price_ceiling"
    assert len(request["satisfying_item_ids"]) == MIN_SATISFYING_ITEMS
    assert request["labelled_satisfying_count"] == MIN_LABELLED_SATISFYING_ITEMS
    assert request["exact_satisfying_count"] == MIN_EXACT_SATISFYING_ITEMS
    assert request["hard_constraint"] == {"attribute": "Price", "operator": "<=", "value": 9.4}
    assert constraint_is_satisfied(request, pool, schema)


def test_categorical_constraint_uses_schema_alias_and_required_labelled_exact_counts() -> None:
    pool = [
        {"item_id": f"b{i}", "esci_label": "E" if i in {0, 1} else ("S" if i < 5 else None),
         "catalog": {"price": None, "details": '{"Colour": "Blue"}'}}
        for i in range(15)
    ]
    schema = {"attributes": [{"canonical_name": "color", "aliases": ["Colour"], "value_type": "categorical"}]}
    request = build_request("blue product", pool, "{query}; {constraint}", schema)
    assert request is not None
    assert request["constraint_type"] == "categorical:color"
    assert len(request["satisfying_item_ids"]) == MIN_SATISFYING_ITEMS
    assert request["labelled_satisfying_count"] == MIN_LABELLED_SATISFYING_ITEMS
    assert request["exact_satisfying_count"] == MIN_EXACT_SATISFYING_ITEMS
    assert constraint_is_satisfied(request, pool, schema)


def test_request_rejects_fifteen_matches_without_label_and_exact_minima() -> None:
    for labels in (["E", "S", "S", "S"], ["E", "S", "S", "S", "S"]):
        pool = [
            {
                "item_id": f"item-{index}",
                "esci_label": labels[index] if index < len(labels) else None,
                "catalog": {"price": "$10.00"},
            }
            for index in range(MIN_SATISFYING_ITEMS)
        ]
        assert build_request("test product", pool, "{query}: {constraint}", {"attributes": []}) is None


def test_bm25_pool_contains_all_judgments_and_excludes_them_from_distractors() -> None:
    rows = [
        {"query_id": "q1", "item_id": "a", "product_id": "a", "esci_label": "E", "query": "blue lamp", "seller_text": "bright blue lamp", "product_brand": "BrandA", "catalog": {"title": "lamp"}},
        {"query_id": "q1", "item_id": "b", "product_id": "b", "esci_label": "S", "query": "blue lamp", "seller_text": "blue desk light", "product_brand": "BrandB", "catalog": {"title": "desk light"}},
        *[
            {"query_id": f"other{i}", "item_id": f"x{i}", "product_id": f"x{i}", "esci_label": "E", "seller_text": f"blue lamp model {i}", "product_brand": f"Brand{i}", "catalog": {"title": "blue lamp"}}
            for i in range(20)
        ],
    ]
    corpus = attach_search_text(rows)
    index = BM25Index.build(corpus, "seller_index_text")
    pool = build_query_pool("q1", "blue lamp", rows[:2], corpus, index, distractor_count=3)
    assert [row["pool_role"] for row in pool[:2]] == ["labeled", "labeled"]
    assert len(pool) == 5
    assert {row["item_id"] for row in pool[:2]} == {"a", "b"}
    assert not ({row["item_id"] for row in pool[2:]} & {"a", "b"})
    assert all(row["esci_label"] is None for row in pool[2:])


def test_memory_chain_validity() -> None:
    pools = {
        "q1": [
            {"item_id": "a", "product_brand": "BrandA", "pool_role": "labeled"},
            {"item_id": "b", "product_brand": "BrandB", "pool_role": "labeled"},
        ],
        "q2": [
            {"item_id": "c", "product_brand": "BrandA"},
            {"item_id": "d", "product_brand": "BrandB"},
            {"item_id": "e", "product_brand": "BrandC"},
            {"item_id": "f", "product_brand": "BrandD"},
        ],
    }
    chains = build_memory_chains(["q1", "q2"], pools, seed=13, count=1)
    assert len(chains) == 1
    assert validate_memory_chain(chains[0], pools)


def test_memory_chain_builder_skips_brand_constraint_queries() -> None:
    pools = {
        "q1": [{"item_id": "x", "product_brand": "BrandA", "pool_role": "labeled"}],
        "q2": [{"item_id": "a", "product_brand": "BrandA", "pool_role": "labeled"}],
        "q3": [
            {"item_id": "b", "product_brand": "BrandA"},
            {"item_id": "c", "product_brand": "BrandB"},
            {"item_id": "d", "product_brand": "BrandC"},
            {"item_id": "e", "product_brand": "BrandD"},
        ],
    }
    chains = build_memory_chains(
        ["q1", "q2", "q3"], pools, seed=13, count=16, excluded_query_ids={"q1"}
    )
    assert chains
    assert all("q1" not in {row["session1_query_id"], row["session2_query_id"]} for row in chains)


def test_logged_t2_outputs_have_no_excluded_queries_and_satisfied_requests() -> None:
    exclusion_path = PROJECT_ROOT / "data/elsa/cgcr_used_queries.json"
    split_root = PROJECT_ROOT / "data/elsa/splits"
    if not exclusion_path.exists():
        assert not split_root.exists()
        return
    exclusion = json.loads(exclusion_path.read_text(encoding="utf-8"))
    paths = load_paths()
    for category in CATEGORIES:
        split_path = split_root / f"{category}.parquet"
        if not split_path.exists():
            continue
        split_rows = pq.read_table(split_path).to_pylist()
        excluded = set(exclusion["by_category"][category]["excluded_query_ids_with_reasons"])
        drawn = {str(row["query_id"]) for row in split_rows}
        assert not drawn & excluded
        assert len(split_rows) == 140

        pool_rows = pq.read_table(PROJECT_ROOT / "data/elsa/pools" / f"{category}.parquet").to_pylist()
        pools: dict[str, list[dict]] = {}
        for row in pool_rows:
            pools.setdefault(str(row["pool_query_id"]), []).append(row)
        request_rows = pq.read_table(PROJECT_ROOT / "data/elsa/requests" / f"{category}.parquet").to_pylist()
        schema_path = paths["cgcr_root"] / "configs" / "schemas" / f"{category}.yaml"
        schema = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
        for request in request_rows:
            pool = pools[str(request["query_id"])]
            satisfying = set(request["satisfying_item_ids"])
            satisfying_rows = [row for row in pool if str(row["item_id"]) in satisfying]
            assert len(satisfying_rows) >= MIN_SATISFYING_ITEMS
            assert sum(row.get("pool_role") == "labeled" for row in satisfying_rows) >= MIN_LABELLED_SATISFYING_ITEMS
            assert sum(row.get("esci_label") == "E" for row in satisfying_rows) >= MIN_EXACT_SATISFYING_ITEMS
            assert constraint_is_satisfied(request, pool, schema)
            constraint = json.loads(request["hard_constraint_json"])
            products = [Product.from_pool_row(row) for row in pool]
            actual = {product.item_id for product in filter_products(
                products, [HardConstraint.model_validate(constraint)], request.get("constraint_attribute_aliases", [])
            )}
            assert actual == satisfying
