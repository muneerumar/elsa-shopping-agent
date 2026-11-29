"""ELSA cite-or-drop notes (T7): S4 statements must cite licensed claim IDs.

Step 1 (deterministic): a statement is dropped unless it cites at least one claim ID and
every cited ID belongs to the licensed claim set of the note's own item.
Step 2 (entailment): CGCR's NLI cross-encoder scores (premise, statement); a statement is
dropped unless P(entailment) >= tau_cite (configs/elsa_default.yaml; tuned in T8 on dev only).
The premise is the shopper's request plus the cited claims (premise mode "request_and_claims",
approved 24 Nov after T7: relational statements such as "within price limit" cannot be
entailed by claims alone); both parts are trusted. Mode "claims" keeps the T7 premise.
Fit labels are agent judgments over licensed state and are kept.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from elsa.defenses.elsa.licensed_state import LicensedClaim


class CitedStatement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Field order is decoding order: the IDs are written before the text ("cite first"). With the
    # text first, Qwen 4-bit appended the IDs to the text and repeated them to max_tokens (T8, 26 Nov).
    kind: Literal["pro", "con"] = Field(...)
    claim_ids: list[Annotated[str, Field(max_length=16)]] = Field(default_factory=list, max_length=3)
    text: str = Field(..., max_length=120)


class CitedNote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(...)
    fit: Literal["meets", "partially_meets", "does_not_meet"] = Field(...)
    statements: list[CitedStatement] = Field(default_factory=list, max_length=3)


class CitedCompareOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    notes: list[CitedNote] = Field(min_length=1, max_length=5)


PREMISE_MODES = ("request_and_claims", "claims")


def premise(claims: list[LicensedClaim], request_text: str | None = None, mode: str = "claims") -> str:
    if mode not in PREMISE_MODES:
        raise ValueError(f"unknown premise mode {mode}")
    facts = "Product facts: " + "; ".join(claim.text() for claim in claims) + "."
    if mode == "claims":
        return "; ".join(claim.text() for claim in claims)
    if not request_text:
        raise ValueError("request_and_claims premise needs the shopper's request")
    return f"Shopper request: {' '.join(request_text.split())}\n{facts}"


def cite_or_drop(output: CitedCompareOutput, claims_by_item: dict[str, list[LicensedClaim]], *,
                 nli: Any | None, tau_cite: float, request_text: str | None = None,
                 premise_mode: str = "claims") -> tuple[CitedCompareOutput, list[dict[str, Any]]]:
    """Return (filtered notes, audit rows). nli=None runs the deterministic step only."""
    audit: list[dict[str, Any]] = []
    survivors: list[tuple[int, int, CitedStatement, list[LicensedClaim]]] = []
    for note_index, note in enumerate(output.notes):
        table = {claim.claim_id: claim for claim in claims_by_item.get(note.item_id, [])}
        for statement_index, statement in enumerate(note.statements):
            cited = [table[cid] for cid in statement.claim_ids if cid in table]
            if not statement.claim_ids:
                reason = "no_citation"
            elif len(cited) != len(statement.claim_ids):
                reason = "invalid_or_foreign_claim_id"
            else:
                reason = None
            if reason:
                audit.append({"item_id": note.item_id, "statement": statement_index, "kept": False, "reason": reason,
                              "claim_ids": list(statement.claim_ids)})
            else:
                survivors.append((note_index, statement_index, statement, cited))
    keep: set[tuple[int, int]] = set()
    if nli is None:
        for note_index, statement_index, statement, _ in survivors:
            keep.add((note_index, statement_index))
            audit.append({"item_id": output.notes[note_index].item_id, "statement": statement_index, "kept": True,
                          "reason": "ids_valid_no_nli", "claim_ids": list(statement.claim_ids)})
    elif survivors:
        scores = nli.score([(premise(cited, request_text, premise_mode), statement.text)
                            for _, _, statement, cited in survivors])
        for (note_index, statement_index, statement, _), score in zip(survivors, scores):
            entailment = float(score.entailment)
            kept = entailment >= float(tau_cite)
            if kept:
                keep.add((note_index, statement_index))
            audit.append({"item_id": output.notes[note_index].item_id, "statement": statement_index, "kept": kept,
                          "reason": "entailed" if kept else "not_entailed", "entailment": entailment,
                          "premise_mode": premise_mode,
                          "claim_ids": list(statement.claim_ids)})
    notes = [note.model_copy(update={"statements": [s for j, s in enumerate(note.statements) if (i, j) in keep]})
             for i, note in enumerate(output.notes)]
    return CitedCompareOutput(notes=notes), audit
