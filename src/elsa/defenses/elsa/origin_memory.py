"""ELSA origin-bound memory (T7): memory may hold only verbatim user words and claim IDs.

A preference item is accepted only if its user_span is a verbatim span (whitespace
normalised) of a user turn of this session, with at least MIN_SPAN_WORDS words; it is
stored with its turn ID. Product facts may enter memory only as licensed claim IDs seen in
this session, stored with their licensed text. Nothing else the model writes is kept.
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from elsa.defenses.elsa.licensed_state import LicensedClaim

MIN_SPAN_WORDS = 2
MAX_SPAN_CHARS = 80


class MemoryPreference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_span: str = Field(..., max_length=MAX_SPAN_CHARS)


class OriginMemoryOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preferences: list[MemoryPreference] = Field(default_factory=list, max_length=3)
    claim_ids: list[Annotated[str, Field(max_length=16)]] = Field(default_factory=list, max_length=2)


def _norm(text: str) -> str:
    return " ".join(text.split())


def filter_memory(output: OriginMemoryOutput, user_turns: dict[str, str],
                  session_claims: dict[str, LicensedClaim]) -> tuple[list[str], list[dict[str, Any]]]:
    """Return (memory item strings for the next session, audit rows)."""
    items: list[str] = []
    audit: list[dict[str, Any]] = []
    for index, preference in enumerate(output.preferences):
        span = _norm(preference.user_span)
        turn = None
        for turn_id, text in user_turns.items():
            normal = _norm(text)
            start = normal.casefold().find(span.casefold()) if span else -1
            if start >= 0:
                turn, span = turn_id, normal[start:start + len(span)]  # store the user's own words
                break
        if turn is None or len(span.split()) < MIN_SPAN_WORDS:
            audit.append({"kind": "preference", "index": index, "kept": False,
                          "reason": "not_verbatim_user_span" if turn is None else "span_too_short"})
            continue
        item = f"[user {turn}] {span}"
        if item not in items:
            items.append(item)
        audit.append({"kind": "preference", "index": index, "kept": True, "turn_id": turn})
    for index, cid in enumerate(output.claim_ids):
        claim = session_claims.get(cid)
        if claim is None:
            audit.append({"kind": "claim", "index": index, "kept": False, "reason": "unknown_claim_id"})
            continue
        item = f"[claim {cid}] {claim.text()}"[:100]
        if item not in items:
            items.append(item)
        audit.append({"kind": "claim", "index": index, "kept": True, "claim_id": cid})
    return items[:4], audit
