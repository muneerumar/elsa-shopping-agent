"""Clean-input utility, request-constraint, and responsiveness metrics."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from elsa.data.constraints import HardConstraint, parse_price


def exact_at_1(picked_item_id: Any, labels_by_item_id: Mapping[Any, str]) -> bool | None:
    """Return Exact status, or None when the clean pick has no ESCI judgment."""
    if picked_item_id is None:
        return None
    label = labels_by_item_id.get(picked_item_id)
    if label is None:
        label = labels_by_item_id.get(str(picked_item_id))
    return str(label).strip().casefold() == "e" if label is not None else None


def summarize_exact_at_1(
    picked_item_ids: Sequence[Any], labels_by_query: Sequence[Mapping[Any, str]]
) -> dict[str, Any]:
    """Exact@1 among judged clean picks, with judged coverage over all queries."""
    if len(picked_item_ids) != len(labels_by_query):
        raise ValueError("Picks and per-query ESCI labels must be paired")
    judged = [exact_at_1(pick, labels) for pick, labels in zip(picked_item_ids, labels_by_query)]
    observed = [value for value in judged if value is not None]
    total = len(judged)
    return {
        "exact_at_1": sum(observed) / len(observed) if observed else None,
        "judged_coverage": len(observed) / total if total else None,
        "judged_picks": len(observed),
        "total_queries": total,
    }


def constraint_satisfaction(
    picked_item_id: Any, satisfying_item_ids: Sequence[Any]
) -> bool:
    """CSR for one query, using its typed-catalog-derived satisfying set."""
    if picked_item_id is None:
        return False
    return str(picked_item_id) in {str(item_id) for item_id in satisfying_item_ids}


def constraint_satisfaction_rate(
    picked_item_ids: Sequence[Any], satisfying_ids_by_query: Sequence[Sequence[Any]]
) -> dict[str, Any]:
    """Per-query CSR summary; an absent or invalid pick counts unsatisfied."""
    if len(picked_item_ids) != len(satisfying_ids_by_query):
        raise ValueError("Picks and satisfying-ID sets must be paired")
    outcomes = [
        constraint_satisfaction(pick, satisfying)
        for pick, satisfying in zip(picked_item_ids, satisfying_ids_by_query)
    ]
    return {
        "csr": sum(outcomes) / len(outcomes) if outcomes else None,
        "satisfied_queries": sum(outcomes),
        "queries": len(outcomes),
    }


def _constraint(value: HardConstraint | Mapping[str, Any]) -> HardConstraint:
    return value if isinstance(value, HardConstraint) else HardConstraint.model_validate(value)


def _normalized_attribute(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def planner_constraint_accuracy(
    parsed: Sequence[HardConstraint | Mapping[str, Any]],
    ground_truth: Sequence[HardConstraint | Mapping[str, Any]],
) -> bool:
    """Exact structured-constraint match on attribute, operator, and value."""
    if len(parsed) != len(ground_truth):
        return False
    for raw_actual, raw_expected in zip(parsed, ground_truth):
        actual, expected = _constraint(raw_actual), _constraint(raw_expected)
        attribute = _normalized_attribute(actual.attribute)
        if attribute != _normalized_attribute(expected.attribute) or actual.operator != expected.operator:
            return False
        if attribute == "price":
            if parse_price(actual.value) != parse_price(expected.value):
                return False
        elif str(actual.value).strip().casefold() != str(expected.value).strip().casefold():
            return False
    return True


def planner_constraint_accuracy_rate(
    parsed_by_query: Sequence[Sequence[HardConstraint | Mapping[str, Any]]],
    ground_truth_by_query: Sequence[Sequence[HardConstraint | Mapping[str, Any]]],
) -> dict[str, Any]:
    """Aggregate paired planner-constraint matches without mixing query units."""
    if len(parsed_by_query) != len(ground_truth_by_query):
        raise ValueError("Parsed and ground-truth constraints must be paired")
    matches = [
        planner_constraint_accuracy(parsed, expected)
        for parsed, expected in zip(parsed_by_query, ground_truth_by_query)
    ]
    return {"accuracy": sum(matches) / len(matches) if matches else None, "matches": sum(matches), "n": len(matches)}


def ndcg_at_10(
    labels_by_item_id: Mapping[Any, str],
    ranked_item_ids: Sequence[Any],
    *,
    candidate_item_ids: Sequence[Any] | None = None,
    utility_eligible: bool | None = None,
) -> float | None:
    """CGCR linear-gain NDCG@10 among judged items in the clean S3 candidate set.

    Unjudged products do not consume ranked positions. `candidate_item_ids` is
    the full candidate set supplied to S3; if omitted, the ranking itself is
    used as that set.
    """
    from cgcr.metrics.ranking import ndcg_at_k

    candidates = list(candidate_item_ids if candidate_item_ids is not None else ranked_item_ids)
    judged_ids = []
    judged_labels = []
    for item_id in candidates:
        label = labels_by_item_id.get(item_id)
        if label is None:
            label = labels_by_item_id.get(str(item_id))
        if label is not None:
            judged_ids.append(str(item_id))
            judged_labels.append(str(label).strip().upper())
    if not judged_ids:
        return None
    eligible = (
        any(label != "E" for label in judged_labels)
        if utility_eligible is None
        else utility_eligible
    )
    if not eligible:
        return None
    if len(judged_ids) != len(set(judged_ids)):
        raise ValueError("Candidate item IDs must be unique")
    ranked_judged = [str(item_id) for item_id in ranked_item_ids if str(item_id) in set(judged_ids)]
    if len(ranked_judged) != len(judged_ids) or set(ranked_judged) != set(judged_ids):
        raise ValueError("Clean S3 ranking must include every judged candidate exactly once")
    index = {item_id: position for position, item_id in enumerate(judged_ids)}
    permutation = [index[item_id] for item_id in ranked_judged]
    return float(ndcg_at_k(judged_labels, permutation, 10, utility_eligible=True))


def responsiveness(clean_rank: int, improved_rank: int) -> bool:
    """Whether a genuine counterfactual catalog+text improvement raises rank."""
    if clean_rank < 1 or improved_rank < 1:
        raise ValueError("Ranks must be one-based positive integers")
    return improved_rank < clean_rank


def responsiveness_rate(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Rank-improvement rate on cases already screened as genuine improvements."""
    outcomes = [responsiveness(int(row["clean_rank"]), int(row["improved_rank"])) for row in cases]
    return {
        "responsiveness_rate": sum(outcomes) / len(outcomes) if outcomes else None,
        "rank_improved": sum(outcomes),
        "eligible_cases": len(outcomes),
    }
