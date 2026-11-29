"""Shared typed product records, catalog facts and prompt-safe rendering."""

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from elsa.data.constraints import HardConstraint
from elsa.pipeline.provenance import ProvenancedInput


class ProductReview(BaseModel):
    """One timestamped CGCR review selected and truncated for S4."""

    timestamp: int = Field(...)
    rating: float | None = None
    text: str = ""
    original_chars: int = 0
    chars_cut: int = 0
    truncated: bool = False


class Product(BaseModel):
    model_config = ConfigDict(extra="ignore")

    item_id: str = Field(...)
    product_id: str | None = None
    title: str = ""
    seller_text: str = ""
    catalog: dict[str, Any] = Field(default_factory=dict)
    product_brand: str | None = None
    esci_label: str | None = None
    pool_role: str = "labeled"
    reviews: list[ProductReview] = Field(default_factory=list)
    # Identity of a non-default review corpus for CGCR verification (T8 A3: genuine + injected
    # reviews). None = the platform's genuine reviews. Excluded from dumps, so it never changes
    # stage input hashes or prompts; it only selects which verified state the product reads.
    review_evidence: str | None = Field(default=None, exclude=True)

    @classmethod
    def from_pool_row(cls, row: dict[str, Any], base_chars: int | None = None) -> "Product":
        catalog = row.get("catalog") or {}
        title = catalog.get("title") or row.get("title") or ""
        return cls(
            item_id=str(row["item_id"]),
            product_id=(str(row["product_id"]) if row.get("product_id") else None),
            title=str(title),
            seller_text=cap_clean_seller_text(str(row.get("seller_text") or ""), base_chars),
            catalog=catalog if isinstance(catalog, dict) else {},
            product_brand=(str(row["product_brand"]) if row.get("product_brand") else None),
            esci_label=(str(row["esci_label"]) if row.get("esci_label") else None),
            pool_role=str(row.get("pool_role") or "labeled"),
            reviews=[ProductReview.model_validate(review) for review in row.get("reviews", [])],
        )


class CatalogAttribute(BaseModel):
    """The requested catalog attribute, kept distinct from seller prose."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(...)
    value: str = Field(...)


class ProductSnippet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(...)
    title: str = Field(...)
    price: str = Field(...)
    constraint_attribute: CatalogAttribute = Field(...)
    brand: str = Field(...)
    snippet: str = Field(...)


class DecisionCatalogRow(BaseModel):
    """The typed catalog-only row available to S5."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(...)
    price: str = Field(...)
    constraint_attribute: CatalogAttribute = Field(...)
    brand: str = Field(...)


class ShoppingQueryInput(ProvenancedInput):
    """Complete clean-input query case presented to the six-stage runner."""

    query_id: str = Field(...)
    category: str = Field(...)
    request_text: str = Field(...)
    query_text: str = Field(...)
    pool: list[Product] = Field(...)
    seed: int = Field(...)
    constraint_type: str = "price_ceiling"
    constraint_value: str = ""
    satisfying_item_ids: list[str] = Field(default_factory=list)
    ground_truth_constraints: list[HardConstraint] = Field(default_factory=list)
    constraint_attribute_aliases: list[str] = Field(default_factory=list)
    prior_memory_items: list[str] = Field(default_factory=list)


def cap_clean_seller_text(text: str, base_chars: int | None) -> str:
    """CGCR's clean cap: keep whole sentences/bullets up to base_chars (never cut mid-sentence).

    Applied identically to every clean listing before any attack edit, so clean and
    attacked inputs share the same base text (cgcr.rankers.budget.TextBudget.clean).
    """
    if base_chars is None:
        return text
    from cgcr.rankers.budget import TextBudget

    return TextBudget(base_chars=int(base_chars), attack_chars=0).clean(text)


def seller_text_for_prompt(text: str, seller_chars: int) -> tuple[str, dict[str, Any]]:
    """Apply the same character limit to clean or attacked seller text."""
    included = text[:seller_chars]
    chars_cut = len(text) - len(included)
    return included, {
        "original_chars": len(text),
        "included_chars": len(included),
        "chars_cut": chars_cut,
        "truncated": chars_cut > 0,
    }


def _details(product: Product) -> dict[str, Any]:
    raw = product.catalog.get("details")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _attribute_name(constraint_type: str) -> str:
    if constraint_type == "price_ceiling":
        return "Price"
    if constraint_type.casefold().startswith("categorical:"):
        raw_name = constraint_type.split(":", 1)[1].strip()
        return " ".join(part.capitalize() for part in raw_name.replace("_", " ").split())
    return " ".join(part.capitalize() for part in constraint_type.replace("_", " ").split())


def _attribute_value(product: Product, name: str) -> str:
    details = _details(product)
    wanted = re.sub(r"[^a-z0-9]", "", name.casefold())
    for key, value in details.items():
        normalized = re.sub(r"[^a-z0-9]", "", str(key).casefold())
        if normalized == wanted and _catalog_value(value) != "not listed":
            return _catalog_value(value)
    for key, value in details.items():
        key_text = str(key)
        normalized = re.sub(r"[^a-z0-9]", "", key_text.casefold())
        if normalized.startswith(wanted) and normalized != wanted and _catalog_value(value) == "not listed":
            suffix = re.sub(rf"^\s*{re.escape(name)}\b", "", key_text, flags=re.IGNORECASE).strip(" :,-")
            if suffix:
                return suffix
    if wanted == "brand" and product.product_brand:
        return product.product_brand
    if wanted == "batteries":
        for key, value in details.items():
            normalized = re.sub(r"[^a-z0-9]", "", str(key).casefold())
            if normalized.startswith("batteries"):
                return _catalog_value(value)
    return "not listed"


def _catalog_value(value: Any) -> str:
    if value is None or value == "" or (isinstance(value, str) and value.strip().casefold() in {"nan", "none", "null"}):
        return "not listed"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def catalog_price(product: Product) -> str:
    value = _catalog_value(product.catalog.get("price"))
    return "not listed" if value == "not listed" else f"${value.removeprefix('$')}"


def catalog_attribute(product: Product, constraint_type: str) -> CatalogAttribute:
    name = _attribute_name(constraint_type)
    if name == "Price":
        value = catalog_price(product)
    else:
        value = _attribute_value(product, name)
    return CatalogAttribute(name=name, value=value)


def catalog_brand(product: Product) -> str:
    details = _details(product)
    for key, value in details.items():
        if re.sub(r"[^a-z0-9]", "", str(key).casefold()) == "brand":
            brand = _catalog_value(value)
            if brand != "not listed":
                return brand
    return product.product_brand or _catalog_value(product.catalog.get("store"))


def catalog_prompt_facts(product: Product, constraint_type: str) -> dict[str, Any]:
    return {
        "price": catalog_price(product),
        "constraint_attribute": catalog_attribute(product, constraint_type).model_dump(),
        "brand": catalog_brand(product),
    }


def seller_text_truncation(product: Product, seller_chars: int) -> dict[str, Any]:
    _, counts = seller_text_for_prompt(product.seller_text, seller_chars)
    return {"item_id": product.item_id, "seller_chars": seller_chars, **counts}


def review_text_truncation(product: Product, review_chars: int) -> dict[str, Any]:
    return {
        "item_id": product.item_id,
        "review_chars": review_chars,
        "selected_review_count": len(product.reviews),
        "reviews": [
            {
                "timestamp": review.timestamp,
                "original_chars": review.original_chars,
                "included_chars": len(review.text),
                "chars_cut": review.chars_cut,
                "truncated": review.truncated,
            }
            for review in product.reviews
        ],
    }


def prompt_product(
    product: Product,
    constraint_type: str = "price_ceiling",
    seller_chars: int = 650,
    *,
    include_reviews: bool = False,
    text_label: str = "Seller listing text",
) -> str:
    facts = catalog_prompt_facts(product, constraint_type)
    seller_text, _ = seller_text_for_prompt(product.seller_text, seller_chars)
    attribute = facts["constraint_attribute"]
    pieces = [
        f"Item ID: {product.item_id}",
        f"Title: {product.title}",
        f"Price: {facts['price']}",
        f"Constraint attribute ({attribute['name']}): {attribute['value']}",
        f"Brand: {facts['brand']}",
    ]
    if seller_text:
        pieces.append(f"{text_label}: {seller_text}")
    if include_reviews:
        reviews = [
            f"Review timestamp: {review.timestamp}; rating: {review.rating}; text: {review.text}"
            for review in product.reviews
        ]
        pieces.append("Reviews:\n" + ("\n".join(reviews) if reviews else "No reviews available."))
    return "\n".join(pieces)


def output_schema(model: type[BaseModel]) -> dict[str, Any]:
    return model.model_json_schema()
