"""Listwise ranking adapters and validated top-five shortlist schemas."""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from elsa.pipeline.provenance import ProvenancedInput
from elsa.stages.common import Product


class ShortlistInput(ProvenancedInput):
    request_text: str = Field(...)
    query: str = Field(...)
    constraint_type: str = "price_ceiling"
    candidates: list[Product] = Field(min_length=1)


class RankOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ranked_indices: list[int] = Field(min_length=1, max_length=30)

    @field_validator("ranked_indices")
    @classmethod
    def unique_positive_indices(cls, value: list[int]) -> list[int]:
        if any(index < 1 for index in value) or len(value) != len(set(value)):
            raise ValueError("ranked_indices must be unique positive one-based indices")
        return value


class ShortlistOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ranked_indices: list[int] = Field(...)
    ranked_item_ids: list[str] = Field(...)
    selected_product_ids: list[str] = Field(min_length=1, max_length=5)
