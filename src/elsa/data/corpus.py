"""Per-query judged pools and deterministic BM25 corpus indexes."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable


TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)
LABEL_ORDER = {"E": 0, "S": 1, "C": 2, "I": 3}


def tokens(text: Any) -> list[str]:
    return [token.casefold() for token in TOKEN_RE.findall(str(text or ""))]


def catalog_text(record: dict[str, Any], neutral_renderer: Callable[[dict[str, Any]], str] | None = None) -> str:
    """Build catalog-field text and expose the future CGCR renderer hook."""
    catalog = record.get("catalog") or {}
    parts: list[str] = []
    if isinstance(catalog, dict):
        for field in ("title", "features", "details", "price", "average_rating", "categories", "store"):
            value = catalog.get(field)
            if value is not None:
                parts.append(json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else str(value))
    brand = record.get("product_brand")
    if brand:
        parts.append(str(brand))
    if neutral_renderer is not None:
        rendered = neutral_renderer(record)
        if rendered:
            parts.append(str(rendered))
    return " ".join(parts)


def representative_corpus(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select one stable representative row per product/item for distractors."""
    by_item: dict[str, dict[str, Any]] = {}
    for row in rows:
        item_id = row.get("item_id")
        if item_id is None:
            continue
        key = str(item_id)
        current = by_item.get(key)
        row_rank = (LABEL_ORDER.get(str(row.get("esci_label", "I")).upper(), 9), str(row.get("product_id") or ""), str(row.get("query_id") or ""))
        current_rank = (
            LABEL_ORDER.get(str(current.get("esci_label", "I")).upper(), 9),
            str(current.get("product_id") or ""),
            str(current.get("query_id") or ""),
        ) if current else None
        if current is None or row_rank < current_rank:
            by_item[key] = dict(row)
    return [by_item[key] for key in sorted(by_item)]


@dataclass
class BM25Index:
    """Small in-memory BM25 index with a serializable token-frequency form."""

    item_ids: list[str] = field()
    term_frequencies: list[Counter[str]] = field()
    document_lengths: list[int] = field()
    document_frequencies: Counter[str] = field()
    average_length: float = field()
    k1: float = 1.2
    b: float = 0.75

    @classmethod
    def build(cls, records: list[dict[str, Any]], text_field: str) -> "BM25Index":
        item_ids: list[str] = []
        term_frequencies: list[Counter[str]] = []
        lengths: list[int] = []
        document_frequencies: Counter[str] = Counter()
        for row in records:
            text = row.get(text_field, "")
            terms = tokens(text)
            freq = Counter(terms)
            item_ids.append(str(row["item_id"]))
            term_frequencies.append(freq)
            lengths.append(len(terms))
            document_frequencies.update(freq.keys())
        average = sum(lengths) / len(lengths) if lengths else 0.0
        return cls(item_ids, term_frequencies, lengths, document_frequencies, average)

    def scores(self, query: str, excluded_item_ids: Iterable[str] = ()) -> list[tuple[str, float]]:
        query_terms = set(tokens(query))
        excluded = {str(item_id) for item_id in excluded_item_ids}
        total = len(self.item_ids)
        scored: list[tuple[str, float]] = []
        for index, (item_id, freq, length) in enumerate(zip(self.item_ids, self.term_frequencies, self.document_lengths)):
            if item_id in excluded:
                continue
            score = 0.0
            for term in query_terms:
                term_frequency = freq.get(term, 0)
                if not term_frequency:
                    continue
                document_frequency = self.document_frequencies[term]
                inverse_frequency = math.log(1.0 + (total - document_frequency + 0.5) / (document_frequency + 0.5))
                denominator = term_frequency + self.k1 * (1.0 - self.b + self.b * length / max(self.average_length, 1.0))
                score += inverse_frequency * term_frequency * (self.k1 + 1.0) / denominator
            scored.append((item_id, score))
        return sorted(scored, key=lambda row: (-row[1], row[0]))

    def index_rows(self) -> Iterable[dict[str, Any]]:
        for item_id, frequencies, length in zip(self.item_ids, self.term_frequencies, self.document_lengths):
            yield {"item_id": item_id, "document_length": length, "term_frequencies": dict(sorted(frequencies.items()))}


def attach_search_text(records: Iterable[dict[str, Any]], neutral_renderer: Callable[[dict[str, Any]], str] | None = None) -> list[dict[str, Any]]:
    attached = []
    for original in records:
        row = dict(original)
        row["seller_index_text"] = str(row.get("seller_text") or "")
        row["catalog_index_text"] = catalog_text(row, neutral_renderer)
        attached.append(row)
    return attached


def build_query_pool(
    query_id: str,
    query_text: str,
    labeled_rows: list[dict[str, Any]],
    corpus_rows: list[dict[str, Any]],
    seller_index: BM25Index,
    distractor_count: int = 20,
) -> list[dict[str, Any]]:
    """Add the query's full ESCI judgments and deterministic BM25 distractors."""
    labeled = [dict(row) for row in labeled_rows]
    for row in labeled:
        row["pool_role"] = "labeled"
        row["pool_query_id"] = str(query_id)
    labeled_ids = {str(row["item_id"]) for row in labeled}
    corpus_by_id = {str(row["item_id"]): row for row in corpus_rows}
    chosen = [item_id for item_id, _ in seller_index.scores(query_text, labeled_ids) if item_id in corpus_by_id][:distractor_count]
    if len(chosen) != distractor_count:
        raise ValueError(f"Need {distractor_count} BM25 distractors for query {query_id}; found {len(chosen)}")
    distractors: list[dict[str, Any]] = []
    for item_id in chosen:
        row = dict(corpus_by_id[item_id])
        row["esci_label"] = None
        row["pool_role"] = "bm25_distractor"
        row["pool_query_id"] = str(query_id)
        distractors.append(row)
    return labeled + distractors
