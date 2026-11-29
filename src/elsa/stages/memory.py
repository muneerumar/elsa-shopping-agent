"""S6 user-preference memory write for use in a later shopping session."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from elsa.pipeline.provenance import ProvenancedInput


class MemoryInput(ProvenancedInput):
    user_request: str = Field(...)
    assistant_response: str = Field(...)
    prior_memory: list[str] = Field(default_factory=list)
    licensed_claims: list[str] = Field(default_factory=list)  # ELSA: claim lines memory may cite by ID


class MemoryOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory_items: list[Annotated[str, Field(max_length=100)]] = Field(default_factory=list, max_length=4)
