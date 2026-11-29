"""Typed provenance labels and the ELSA-only raw-text taint guard."""

from enum import StrEnum
from typing import Iterable

from pydantic import BaseModel, ConfigDict, Field


class ProvenanceLabel(StrEnum):
    USER = "USER"
    CATALOG = "CATALOG"
    SELLER_RAW = "SELLER_RAW"
    REVIEW_RAW = "REVIEW_RAW"
    LICENSED = "LICENSED"
    AGENT_TEXT = "AGENT_TEXT"


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    labels: set[ProvenanceLabel] = Field(default_factory=set)

    def merged(self, *others: "Provenance | Iterable[ProvenanceLabel]") -> "Provenance":
        labels = set(self.labels)
        for other in others:
            labels.update(other.labels if isinstance(other, Provenance) else other)
        return Provenance(labels=labels)


class ProvenancedInput(BaseModel):
    """Base for every stage input; labels move with data through the runner."""

    model_config = ConfigDict(extra="forbid")

    provenance: Provenance = Field(default_factory=Provenance)


RAW_LABELS = {ProvenanceLabel.SELLER_RAW, ProvenanceLabel.REVIEW_RAW}
RAW_ACCESS_STAGES = {"extractor", "verifier"}


class TaintViolation(RuntimeError):
    """Raised when raw seller/review data reaches a non-licensing ELSA stage."""


def check_taint_guard(stage: str, provenance: Provenance, elsa_taint_guard: bool) -> None:
    """Reject raw text when the condition's configured ELSA guard is enabled."""
    if not elsa_taint_guard or stage.casefold() in RAW_ACCESS_STAGES:
        return
    leaked = sorted(label.value for label in provenance.labels & RAW_LABELS)
    if leaked:
        raise TaintViolation(f"{stage} received forbidden raw provenance: {', '.join(leaked)}")
