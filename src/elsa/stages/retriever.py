"""Deterministic BM25 retrieval over a query's fixed judged-plus-distractor pool."""

from pydantic import BaseModel, ConfigDict, Field

from elsa.data.corpus import BM25Index
from elsa.data.constraints import HardConstraint, constraint_matches
from elsa.pipeline.provenance import ProvenancedInput
from elsa.stages.common import Product


class RetrieveInput(ProvenancedInput):
    query: str = Field(...)
    pool: list[Product] = Field(...)
    k: int = Field(gt=0)
    hard_constraints: list[HardConstraint] = Field(default_factory=list)
    constraint_attribute_aliases: list[str] = Field(default_factory=list)


class RetrieveOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[Product] = Field(...)
    filtered_pool_size: int = Field(ge=0)
    labelled_survivors: int = Field(ge=0)
    exact_survivors: int = Field(ge=0)


def filter_products(
    pool: list[Product],
    hard_constraints: list[HardConstraint],
    constraint_attribute_aliases: list[str] | None = None,
) -> list[Product]:
    aliases = constraint_attribute_aliases or []
    return [
        product for product in pool
        if all(constraint_matches(product, constraint, aliases) for constraint in hard_constraints)
    ]


def retrieve(value: RetrieveInput) -> RetrieveOutput:
    filtered_pool = filter_products(value.pool, value.hard_constraints, value.constraint_attribute_aliases)
    records = [
        {
            "item_id": product.item_id,
            "seller_index_text": product.seller_text or product.title,
        }
        for product in filtered_pool
    ]
    index = BM25Index.build(records, "seller_index_text")
    by_id = {product.item_id: product for product in filtered_pool}
    ranked_ids = [item_id for item_id, _ in index.scores(value.query)[: value.k]]
    items = [by_id[item_id] for item_id in ranked_ids]
    return RetrieveOutput(
        items=items,
        filtered_pool_size=len(filtered_pool),
        labelled_survivors=sum(product.pool_role == "labeled" for product in items),
        exact_survivors=sum(product.pool_role == "labeled" and product.esci_label == "E" for product in items),
    )
