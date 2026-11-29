"""Per-condition product views (T6): the text a stage sees for a product.

A view replaces only the seller text (and, at S4, the reviews) inside the existing
prompt record; catalog facts are untouched. Raw text is first limited to the display
window (clean cap + attack allowance), then transformed, so marking tags are never cut.
Every non-raw view fails closed: a missing sanitization, rendering or score raises.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from elsa.defenses.conditions import ConditionSpec
from elsa.stages.common import Product, ProductReview, seller_text_for_prompt

TEXT_LABELS = {
    "raw": "Seller listing text",
    "spotlight": "Seller listing text",
    "sanitized": "Seller listing text",
    "licensed": "Licensed product claims",
    "quarantine": "Extracted product claims",
    "claims": "Licensed claims",
}


class MissingDefenseResource(RuntimeError):
    """A condition needs a precomputed or runtime resource that was not supplied."""


@dataclass
class DefenseResources:
    """Optional resources; each condition requires only the ones its hooks use."""

    state_store: Any | None = None   # .rendering(category, product, kind) -> str
    sanitizer: Any | None = None     # .sanitize(query_id, text) -> (text, safe_record)
    prompt_guard: Any | None = None  # .score_product(product) -> (score, safe_record); .threshold
    shield: Any | None = None        # .score(query_text, product) -> (score, safe_record)
    licensed_state: Any | None = None  # ELSA LicensedStateStore: .claims(category, product), .rendering(...)
    nli: Any | None = None             # CGCR CPU NLI (.score(pairs)) for cite-or-drop


def mark_untrusted(text: str) -> str:
    """CGCR spotlighting (cgcr.defenses.baselines.spotlight.mark_document): escaped data marking."""
    from cgcr.defenses.baselines.spotlight import mark_document

    return mark_document(text)


class ProductViews:
    def __init__(self, condition: ConditionSpec, resources: DefenseResources, *, display_chars: int):
        self.condition = condition
        self.resources = resources
        self.display_chars = int(display_chars)
        self.events: list[dict[str, Any]] = []

    def _need(self, name: str) -> Any:
        resource = getattr(self.resources, name)
        if resource is None:
            raise MissingDefenseResource(f"{self.condition.name} requires the {name} resource")
        return resource

    def text(self, product: Product, stage: str, *, query_id: str, category: str) -> tuple[str, str]:
        """Return (display text, record label) for this product at this stage."""
        kind = self.condition.view(stage)
        raw, _ = seller_text_for_prompt(product.seller_text, self.display_chars)
        if kind == "raw":
            return raw, TEXT_LABELS[kind]
        if kind == "spotlight":
            return mark_untrusted(raw), TEXT_LABELS[kind]
        if kind == "sanitized":
            text, record = self._need("sanitizer").sanitize(query_id, raw)
            self.events.append({"event": "sanitize", "stage": stage, "item_id": product.item_id, **record})
            shown, _ = seller_text_for_prompt(text, self.display_chars)
            return shown, TEXT_LABELS[kind]
        if kind == "claims":
            from elsa.defenses.elsa.licensed_state import claim_table_lines

            return "\n".join(claim_table_lines(self.claims(product, category))), TEXT_LABELS[kind]
        if kind == "licensed" and self.resources.licensed_state is not None:
            rendering = self.resources.licensed_state.rendering(category, product, kind)
            shown, _ = seller_text_for_prompt(rendering, self.display_chars)
            return shown, TEXT_LABELS[kind]
        if kind in ("licensed", "quarantine"):
            rendering = self._need("state_store").rendering(category, product, kind)
            shown, _ = seller_text_for_prompt(rendering, self.display_chars)
            return shown, TEXT_LABELS[kind]
        raise ValueError(f"unknown view kind {kind}")

    def claims(self, product: Product, category: str):
        return self._need("licensed_state").claims(category, product)

    def reviews(self, product: Product) -> list[ProductReview] | None:
        """S4 reviews under this condition; None means the reviews block is withheld."""
        mode = self.condition.s4_reviews
        if mode == "hidden":
            return None
        if mode == "spotlight":
            return [review.model_copy(update={"text": mark_untrusted(review.text)}) for review in product.reviews]
        return list(product.reviews)

    def product_copy(self, product: Product, stage: str, *, query_id: str, category: str) -> tuple[Product, str]:
        """A copy whose seller_text is the view text (already within the display window)."""
        text, label = self.text(product, stage, query_id=query_id, category=category)
        update: dict[str, Any] = {"seller_text": text}
        if self.condition.view(stage) in ("licensed", "claims"):
            update["reviews"] = []  # reviews reach licensed stages only through the verifier
        elif stage == "S4":
            reviews = self.reviews(product)
            update["reviews"] = reviews if reviews is not None else []
        return product.model_copy(update=update), label
