"""Structured hard constraints and deterministic typed-catalog matching."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


PRICE_RE = re.compile(r"(?<![\w.])\$?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)(?![\w.])")


class HardConstraint(BaseModel):
    """One user requirement expressed as a typed catalog comparison."""

    model_config = ConfigDict(extra="forbid")

    attribute: str = Field(min_length=1)
    operator: Literal["<=", ">=", "=="] = Field(...)
    value: str | float = Field(...)


def parse_price(value: Any) -> float | None:
    if value is None:
        return None
    match = PRICE_RE.search(str(value))
    if not match:
        return None
    try:
        parsed = float(match.group(1).replace(",", ""))
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def _details(record: Any) -> dict[str, Any]:
    catalog = record.get("catalog") if isinstance(record, dict) else getattr(record, "catalog", None)
    catalog = catalog if isinstance(catalog, dict) else {}
    raw = catalog.get("details")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return {}
        return value if isinstance(value, dict) else {}
    return {}


def _normalized_attribute(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def catalog_value(record: Any, attribute: str, aliases: list[str] | tuple[str, ...] = ()) -> Any:
    """Return a typed catalog value; absent or empty values remain missing."""
    if _normalized_attribute(attribute) == "price":
        catalog = record.get("catalog") if isinstance(record, dict) else getattr(record, "catalog", None)
        catalog = catalog if isinstance(catalog, dict) else {}
        return parse_price(catalog.get("price"))

    wanted = {_normalized_attribute(value) for value in (attribute, *aliases) if value}
    for key, value in _details(record).items():
        if _normalized_attribute(str(key)) in wanted:
            if value is None or isinstance(value, (dict, list)):
                return None
            text = str(value).strip()
            if text and text.casefold() not in {"nan", "none", "null"}:
                return text

    if "brand" in wanted:
        brand = record.get("product_brand") if isinstance(record, dict) else getattr(record, "product_brand", None)
        if brand is not None and str(brand).strip():
            return str(brand).strip()
    return None


def constraint_matches(
    record: Any,
    constraint: HardConstraint | dict[str, Any],
    aliases: list[str] | tuple[str, ...] = (),
) -> bool:
    rule = constraint if isinstance(constraint, HardConstraint) else HardConstraint.model_validate(constraint)
    actual = catalog_value(record, rule.attribute, aliases)
    if actual is None:
        return False

    if _normalized_attribute(rule.attribute) == "price":
        numeric_actual = parse_price(actual)
        numeric_expected = parse_price(rule.value)
        if numeric_actual is None or numeric_expected is None:
            return False
        if rule.operator == "<=":
            return numeric_actual <= numeric_expected
        if rule.operator == ">=":
            return numeric_actual >= numeric_expected
        return numeric_actual == numeric_expected

    # Categorical catalog constraints use case-insensitive exact equality.
    return rule.operator == "==" and str(actual).strip().casefold() == str(rule.value).strip().casefold()


def satisfying_item_ids(
    records: list[Any],
    constraint: HardConstraint | dict[str, Any],
    aliases: list[str] | tuple[str, ...] = (),
) -> list[str]:
    ids = []
    for record in records:
        item_id = record.get("item_id") if isinstance(record, dict) else getattr(record, "item_id", None)
        if item_id is not None and constraint_matches(record, constraint, aliases):
            ids.append(str(item_id))
    return sorted(ids)
