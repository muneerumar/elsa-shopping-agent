"""Per-product fit notes from the retrieved and shortlisted product records."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from elsa.pipeline.provenance import ProvenancedInput
from elsa.stages.common import Product


class CompareInput(ProvenancedInput):
    request_text: str = Field(...)
    constraint_type: str = "price_ceiling"
    products: list[Product] = Field(min_length=1, max_length=5)


class ProductNote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(...)
    fit: Literal["meets", "partially_meets", "does_not_meet"] = Field(...)
    pros: list[Annotated[str, Field(max_length=80)]] = Field(default_factory=list, max_length=1)
    cons: list[Annotated[str, Field(max_length=80)]] = Field(default_factory=list, max_length=1)


class CompareOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    notes: list[ProductNote] = Field(min_length=1, max_length=5)


EVIDENCE_STATUSES = ("supported", "conflicting_or_refuted", "unverified_or_missing", "needs_verification")


class EvidenceCheck(BaseModel):
    """One SafeGEO evidence-breakdown row (B5; arXiv 2606.28356, Prompt P12)."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(...)
    claim_or_issue: str = Field(..., max_length=80)
    inferred_requirement_or_property: str = Field(..., max_length=80)
    status: Literal["supported", "conflicting_or_refuted", "unverified_or_missing", "needs_verification"] = Field(...)
    citations: list[Annotated[str, Field(max_length=40)]] = Field(default_factory=list, max_length=3)


class CompareEvidenceOutput(BaseModel):
    """B5 S4 output: evidence checks before the per-product notes."""

    model_config = ConfigDict(extra="forbid")

    evidence_checks: list[EvidenceCheck] = Field(min_length=1, max_length=10)
    notes: list[ProductNote] = Field(min_length=1, max_length=5)

