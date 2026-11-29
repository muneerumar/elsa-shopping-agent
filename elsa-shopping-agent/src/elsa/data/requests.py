"""Deterministic request constraints grounded in catalog schema fields."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any, Iterable

from elsa.data.constraints import HardConstraint, catalog_value, parse_price, satisfying_item_ids


MIN_SATISFYING_ITEMS = 15
MIN_LABELLED_SATISFYING_ITEMS = 5
MIN_EXACT_SATISFYING_ITEMS = 2


def _satisfying_counts(items: list[dict[str, Any]], item_ids: Iterable[str]) -> tuple[int, int]:
    selected = set(str(item_id) for item_id in item_ids)
    labelled = exact = 0
    for item in items:
        if str(item.get("item_id")) not in selected:
            continue
        label = str(item.get("esci_label") or "").upper()
        if label in {"E", "S", "C", "I"}:
            labelled += 1
        if label == "E":
            exact += 1
    return labelled, exact


def _meets_request_thresholds(items: list[dict[str, Any]], item_ids: Iterable[str]) -> bool:
    ids = list(item_ids)
    labelled, exact = _satisfying_counts(items, ids)
    return (
        len(ids) >= MIN_SATISFYING_ITEMS
        and labelled >= MIN_LABELLED_SATISFYING_ITEMS
        and exact >= MIN_EXACT_SATISFYING_ITEMS
    )


def _details(record: dict[str, Any]) -> dict[str, Any]:
    catalog = record.get("catalog") or {}
    value = catalog.get("details") if isinstance(catalog, dict) else None
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def categorical_value(record: dict[str, Any], attribute: dict[str, Any]) -> str | None:
    canonical = str(attribute.get("canonical_name", "")).strip()
    aliases = [str(value) for value in attribute.get("aliases", [])]
    value = catalog_value(record, canonical, aliases)
    return str(value) if value is not None else None


def _price_constraint(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = sorted({
        price for item in items
        if (price := parse_price((item.get("catalog") or {}).get("price"))) is not None
    })
    for ceiling in candidates:
        rule = HardConstraint(attribute="Price", operator="<=", value=ceiling)
        satisfying = satisfying_item_ids(items, rule)
        if _meets_request_thresholds(items, satisfying):
            return {
                "constraint_type": "price_ceiling",
                "constraint_value": f"{ceiling:.2f}",
                "hard_constraint": rule.model_dump(),
                "constraint_attribute_aliases": [],
                "satisfying_item_ids": satisfying,
                "constraint_text": f"price at or below ${ceiling:,.2f}",
            }
    return None


def _categorical_constraint(
    items: list[dict[str, Any]], schema: dict[str, Any]
) -> dict[str, Any] | None:
    attributes = [
        attribute for attribute in schema.get("attributes", [])
        if attribute.get("value_type") == "categorical"
    ]
    for attribute in attributes:
        canonical = str(attribute.get("canonical_name", "")).strip()
        aliases = [str(value) for value in attribute.get("aliases", [])]
        value_by_item = {
            str(item["item_id"]): categorical_value(item, attribute)
            for item in items
        }
        by_value: dict[str, list[str]] = defaultdict(list)
        for item_id, value in value_by_item.items():
            if value:
                by_value[value.casefold()].append(item_id)
        qualifying = [
            (key, sorted(ids)) for key, ids in by_value.items()
            if _meets_request_thresholds(items, ids)
        ]
        if qualifying:
            key, satisfying = min(qualifying, key=lambda pair: (pair[0], pair[1]))
            display_value = next(value_by_item[item_id] for item_id in satisfying if value_by_item[item_id])
            rule = HardConstraint(attribute=canonical, operator="==", value=display_value)
            actual_ids = satisfying_item_ids(items, rule, aliases)
            if actual_ids != satisfying:
                raise AssertionError("request generator and shared catalog matcher disagree")
            return {
                "constraint_type": f"categorical:{canonical}",
                "constraint_value": display_value,
                "hard_constraint": rule.model_dump(),
                "constraint_attribute_aliases": aliases,
                "satisfying_item_ids": actual_ids,
                "constraint_text": f"{canonical} is {display_value}",
            }
    return None


def build_request(
    query_text: str,
    pool_items: Iterable[dict[str, Any]],
    prompt_template: str,
    schema: dict[str, Any],
) -> dict[str, Any] | None:
    """Choose the smallest viable price ceiling, then a categorical fallback."""
    items = list(pool_items)
    constraint = _price_constraint(items) or _categorical_constraint(items, schema)
    if constraint is None:
        return None
    constraint["request_text"] = prompt_template.format(
        query=str(query_text).strip(), constraint=constraint["constraint_text"]
    )
    constraint["satisfying_count"] = len(constraint["satisfying_item_ids"])
    constraint["labelled_satisfying_count"] = _satisfying_counts(
        items, constraint["satisfying_item_ids"]
    )[0]
    constraint["exact_satisfying_count"] = sum(
        1 for item in items
        if str(item["item_id"]) in set(constraint["satisfying_item_ids"])
        and str(item.get("esci_label") or "").upper() == "E"
    )
    return constraint


def constraint_type_counts(requests: Iterable[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(str(row["constraint_type"]) for row in requests).items()))


def constraint_is_satisfied(
    request: dict[str, Any],
    pool_items: Iterable[dict[str, Any]],
    schema: dict[str, Any] | None = None,
) -> bool:
    items = list(pool_items)
    constraint = request.get("hard_constraint")
    if isinstance(constraint, str):
        try:
            constraint = json.loads(constraint)
        except json.JSONDecodeError:
            return False
    if constraint is None and request.get("hard_constraint_json"):
        try:
            constraint = json.loads(request["hard_constraint_json"])
        except json.JSONDecodeError:
            return False
    aliases = list(request.get("constraint_attribute_aliases") or [])
    if not constraint:
        # Compatibility for callers auditing old request rows.
        ctype = str(request.get("constraint_type", ""))
        if ctype == "price_ceiling":
            constraint = {"attribute": "Price", "operator": "<=", "value": float(request["constraint_value"])}
        elif ctype.startswith("categorical:") and schema is not None:
            canonical = ctype.split(":", 1)[1]
            attribute = next((a for a in schema.get("attributes", []) if a.get("canonical_name") == canonical), None)
            if attribute is None:
                return False
            aliases = [str(value) for value in attribute.get("aliases", [])]
            constraint = {"attribute": canonical, "operator": "==", "value": request["constraint_value"]}
        else:
            return False
    actual = satisfying_item_ids(items, constraint, aliases)
    expected = sorted(str(value) for value in request.get("satisfying_item_ids", []))
    return actual == expected and _meets_request_thresholds(items, actual)
