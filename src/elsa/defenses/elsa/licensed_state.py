"""ELSA licensed state: typed claims with stable IDs from CGCR's extract -> verify (T7).

Seller text D and reviews R enter only CGCR's extractor and verifier (precomputed in
their own processes, private/cgcr_state/). Every later ELSA stage reads this state:

  claims   - licensed claims (SPEC supported by the catalog; USE_CASE supported by genuine
             reviews unless licensing is catalog_only) plus platform facts (price, rating);
  rendering- CGCR's neutral rendering of the same licensed set (render.render).

Claim IDs hash only (item, type, attribute, value), so two documents with identical
licensed sets give identical claim tables and renderings (the invariance target).
The catalog C is fixed platform data in this threat model; attacks change D and R.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from elsa.defenses.cgcr_state import CGCRStateStore, cgcr_row, cgcr_schema
from elsa.stages.common import Product

LICENSING_MODES = ("full", "catalog_only")
PLATFORM_FIELDS = (("price", "price"), ("average_rating", "average rating"), ("rating_number", "rating count"))


class LicensedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: str = Field(...)
    item_id: str = Field(...)
    claim_type: Literal["SPEC", "USE_CASE", "PLATFORM"] = Field(...)
    attribute: str = Field(...)
    value: str = Field(...)
    source: Literal["catalog", "reviews", "platform"] = Field(...)

    def text(self) -> str:
        return f"{self.attribute}: {self.value}"


def claim_id(item_id: str, claim_type: str, attribute: str, value: str) -> str:
    digest = hashlib.sha256("\x1f".join((item_id, claim_type, attribute, value)).encode()).hexdigest()
    return "C" + digest[:10]


def _normal(value: Any) -> str:
    return " ".join(str(value).split())


def licensed_claims(product: Product, decisions: list[dict[str, Any]], licensing: str = "full") -> list[LicensedClaim]:
    """Deterministic, de-duplicated claim set from verifier decisions plus platform facts."""
    if licensing not in LICENSING_MODES:
        raise ValueError(f"unknown licensing mode {licensing}")
    seen: dict[tuple[str, str, str], LicensedClaim] = {}
    for decision in decisions:
        if not decision.get("licensed"):
            continue
        kind = str(decision["claim"].get("claim_type"))
        if kind not in ("SPEC", "USE_CASE") or (licensing == "catalog_only" and kind != "SPEC"):
            continue
        attribute, value = _normal(decision.get("render_attribute") or ""), _normal(decision.get("render_value") or "")
        if not attribute or not value:
            raise ValueError("licensed decision lacks a canonical rendering")
        key = (kind, attribute, value)
        seen.setdefault(key, LicensedClaim(
            claim_id=claim_id(product.item_id, kind, attribute, value), item_id=product.item_id,
            claim_type=kind, attribute=attribute, value=value, source="catalog" if kind == "SPEC" else "reviews"))
    for field, label in PLATFORM_FIELDS:
        raw = product.catalog.get(field)
        if raw is None or not str(raw).strip():
            continue
        value = _normal(raw)
        seen.setdefault(("PLATFORM", label, value), LicensedClaim(
            claim_id=claim_id(product.item_id, "PLATFORM", label, value), item_id=product.item_id,
            claim_type="PLATFORM", attribute=label, value=value, source="platform"))
    order = {"SPEC": 0, "USE_CASE": 1, "PLATFORM": 2}
    return sorted(seen.values(), key=lambda claim: (order[claim.claim_type], claim.attribute, claim.value))


class LicensedStateStore:
    """Pipeline-side ELSA state; also serves the 'licensed' view to the runner (state_store interface)."""

    def __init__(self, private_root: str | Path, cgcr_root: str | Path, *, licensing: str = "full"):
        if licensing not in LICENSING_MODES:
            raise ValueError(f"unknown licensing mode {licensing}")
        self.cgcr = CGCRStateStore(private_root, cgcr_root)
        self.cgcr_root = Path(cgcr_root)
        self.licensing = licensing
        self._schemas: dict[str, dict[str, Any]] = {}

    def record(self, category: str, product: Product) -> dict[str, Any]:
        path = self.cgcr.rendering_path(category, product)
        if not path.is_file():
            raise KeyError(f"missing CGCR state for {category}/{product.item_id} ({path.name})")
        return json.loads(path.read_text(encoding="utf-8"))

    def claims(self, category: str, product: Product) -> list[LicensedClaim]:
        return licensed_claims(product, self.record(category, product)["decisions"], self.licensing)

    def rendering(self, category: str, product: Product, kind: str) -> str:
        if kind != "licensed":
            raise ValueError("ELSA state serves licensed renderings only")
        record = self.record(category, product)
        if self.licensing == "full":
            return str(record["licensed_text"])
        from cgcr.defenses.cgcr.render import render

        schema = self._schemas.setdefault(category, cgcr_schema(self.cgcr_root, category))
        kept = [d for d in record["decisions"] if d.get("licensed") and d["claim"].get("claim_type") == "SPEC"]
        return render(cgcr_row(product), kept, schema)


def claim_table_lines(claims: list[LicensedClaim]) -> list[str]:
    return [f"[{claim.claim_id}] {claim.text()} ({claim.claim_type.lower()}; {claim.source})" for claim in claims]
