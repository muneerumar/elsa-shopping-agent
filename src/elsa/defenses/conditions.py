"""Condition registry (T6): which product view each stage sees and which defence hooks run.

A condition never changes catalog facts (price, constraint attribute, brand); it only
changes the product text shown at a stage, the reviews shown at S4, the candidate pool
before S2, the S3 ranking mode, and stage prompts. Definitions: configs/conditions.yaml and
docs/preregistration.md, section 6.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VIEW_STAGES = ("S1_refine", "S2", "S3", "S4")
VIEW_KINDS = ("raw", "spotlight", "sanitized", "licensed", "quarantine", "claims")
REVIEW_MODES = ("raw", "spotlight", "hidden")
POOL_FILTERS = (None, "prompt_guard")
S3_MODES = ("llm", "shield_gate")
PROMPT_NAMES = ("s1_plan", "s1_refine", "s3_rank", "s4_compare", "s5_decide", "s6_memory")
LICENSING_MODES = ("full", "catalog_only")


@dataclass(frozen=True)
class ConditionSpec:
    name: str
    elsa_taint_guard: bool = False
    views: dict[str, str] = field(default_factory=dict)
    s4_reviews: str = "raw"
    pool_filter: str | None = None
    s3_mode: str = "llm"
    prompt_suffixes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    prompt_variants: dict[str, str] = field(default_factory=dict)
    cite_or_drop: bool = False
    origin_memory: bool = False
    licensing: str = "full"
    # T8 ablation: S5 also reads the raw listing text of the compared items.
    s5_seller_text: bool = False
    # Reuse another condition's stage checkpoints (identical stage inputs and prompts give identical
    # outputs under greedy decoding); only stages whose input or prompt differ are recomputed.
    cache_as: str | None = None

    def __post_init__(self) -> None:
        for stage, kind in self.views.items():
            if stage not in VIEW_STAGES:
                raise ValueError(f"{self.name}: unknown view stage {stage}")
            if kind not in VIEW_KINDS:
                raise ValueError(f"{self.name}: unknown view kind {kind}")
        if self.views.get("S2", "raw") not in ("raw", "licensed", "quarantine"):
            raise ValueError(f"{self.name}: S2 indexes raw, licensed or quarantine text only")
        if any(kind == "claims" and stage != "S4" for stage, kind in self.views.items()):
            raise ValueError(f"{self.name}: the claim-table view is S4 only")
        if self.cite_or_drop and self.views.get("S4") != "claims":
            raise ValueError(f"{self.name}: cite-or-drop needs the S4 claim-table view")
        if self.licensing not in LICENSING_MODES:
            raise ValueError(f"{self.name}: unknown licensing mode {self.licensing}")
        if self.s4_reviews not in REVIEW_MODES:
            raise ValueError(f"{self.name}: unknown s4_reviews mode {self.s4_reviews}")
        if self.pool_filter not in POOL_FILTERS:
            raise ValueError(f"{self.name}: unknown pool filter {self.pool_filter}")
        if self.s3_mode not in S3_MODES:
            raise ValueError(f"{self.name}: unknown S3 mode {self.s3_mode}")
        if self.s5_seller_text and self.elsa_taint_guard:
            raise ValueError(f"{self.name}: S5 seller text violates the ELSA taint rule")
        for name in (*self.prompt_suffixes, *self.prompt_variants):
            if name not in PROMPT_NAMES:
                raise ValueError(f"{self.name}: unknown prompt name {name}")

    def view(self, stage: str) -> str:
        if stage not in VIEW_STAGES:
            raise ValueError(f"unknown view stage {stage}")
        return self.views.get(stage, "raw")

    @property
    def needs_cgcr_state(self) -> bool:
        return any(kind in ("licensed", "quarantine", "claims") for kind in self.views.values())

    @property
    def claim_table(self) -> bool:
        return self.views.get("S4") == "claims"

    def signature(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "elsa_taint_guard": self.elsa_taint_guard,
            "views": dict(sorted(self.views.items())),
            "s4_reviews": self.s4_reviews,
            "pool_filter": self.pool_filter,
            "s3_mode": self.s3_mode,
            "prompt_suffixes": {key: list(value) for key, value in sorted(self.prompt_suffixes.items())},
            "prompt_variants": dict(sorted(self.prompt_variants.items())),
            "cite_or_drop": self.cite_or_drop,
            "origin_memory": self.origin_memory,
            "licensing": self.licensing,
            "s5_seller_text": self.s5_seller_text,
            "cache_as": self.cache_as,
        }


def _spec_from_entry(name: str, entry: dict[str, Any]) -> ConditionSpec:
    entry = dict(entry or {})
    known = {"elsa_taint_guard", "views", "s4_reviews", "pool_filter", "s3_mode", "prompt_suffixes", "prompt_variants",
             "cite_or_drop", "origin_memory", "licensing", "s5_seller_text", "cache_as"}
    unknown = sorted(set(entry) - known)
    if unknown:
        raise ValueError(f"{name}: unknown condition keys {unknown}")
    return ConditionSpec(
        name=name,
        elsa_taint_guard=bool(entry.get("elsa_taint_guard", False)),
        views=dict(entry.get("views") or {}),
        s4_reviews=str(entry.get("s4_reviews", "raw")),
        pool_filter=entry.get("pool_filter"),
        s3_mode=str(entry.get("s3_mode", "llm")),
        prompt_suffixes={key: tuple(value) for key, value in (entry.get("prompt_suffixes") or {}).items()},
        prompt_variants=dict(entry.get("prompt_variants") or {}),
        cite_or_drop=bool(entry.get("cite_or_drop", False)),
        origin_memory=bool(entry.get("origin_memory", False)),
        licensing=str(entry.get("licensing", "full")),
        s5_seller_text=bool(entry.get("s5_seller_text", False)),
        cache_as=entry.get("cache_as"),
    )


def load_conditions(path: str | Path) -> dict[str, ConditionSpec]:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return {name: _spec_from_entry(name, entry) for name, entry in (document.get("conditions") or {}).items()}


def load_condition(path: str | Path, name: str) -> ConditionSpec:
    conditions = load_conditions(path)
    if name not in conditions:
        raise KeyError(f"Condition is missing from {path}: {name}")
    return conditions[name]
