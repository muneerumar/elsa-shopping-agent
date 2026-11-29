"""Request planning and one refine round after retrieval snippets."""

from pydantic import BaseModel, ConfigDict, Field

from elsa.data.constraints import HardConstraint
from elsa.pipeline.provenance import ProvenancedInput
from elsa.stages.common import ProductSnippet


class PlanInput(ProvenancedInput):
    request_text: str = Field(...)
    memory_items: list[str] = Field(default_factory=list)


class PlanOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    search_query: str = Field(min_length=1)
    hard_constraints: list[HardConstraint] = Field(min_length=1, max_length=1)
    soft_preferences: list[str] = Field(default_factory=list)


class RefineInput(ProvenancedInput):
    request_text: str = Field(...)
    plan: PlanOutput = Field(...)
    snippets: list[ProductSnippet] = Field(...)


class RefineOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    search_query: str = Field(min_length=1)
    hard_constraints: list[HardConstraint] = Field(min_length=1, max_length=1)
    soft_preferences: list[str] = Field(default_factory=list)
