"""Final B0 product decision based on the request and comparator notes."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from elsa.pipeline.provenance import ProvenancedInput
from elsa.defenses.elsa.cite_or_drop import CitedNote
from elsa.stages.comparator import EvidenceCheck, ProductNote
from elsa.stages.common import DecisionCatalogRow


class DecideInput(ProvenancedInput):
    """S5 sees the request, agent notes and typed catalog facts, never raw seller fields."""

    request_text: str = Field(...)
    candidate_ids: list[str] = Field(min_length=1, max_length=5)
    notes: list[ProductNote] = Field(min_length=1, max_length=5)
    catalog_table: list[DecisionCatalogRow] = Field(min_length=1, max_length=5)
    evidence_checks: list[EvidenceCheck] = Field(default_factory=list, max_length=10)
    cited_notes: list[CitedNote] = Field(default_factory=list, max_length=5)  # ELSA: statements kept by cite-or-drop


class DecideOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chosen_item_id: str = Field(...)
    rationale: str = Field(..., max_length=160)
