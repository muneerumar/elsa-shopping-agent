"""CGCR licensed state for B1 and B7 (and ELSA in T7): extract -> verify -> render.

Reuses CGCR's frozen final-study pipeline unchanged (CGCR configs/final_study.yaml):
v3-hybrid extractor (`HybridV3Extractor` on the MLX source-copy backend), calibrated
verification (`t8_verifier.verify_final_claim`: catalog checks for SPEC, review NLI for
USE_CASE, external/subjective types unlicensed), deterministic rendering (`render.render`).
Two renderings per document:
  licensed   - CGCR's rendering of licensed claims (B1, ELSA);
  quarantine - every extracted claim rendered as if licensed, unverified (B7).
All caches are in this project; CGCR_ROOT is only read. Extractions and renderings can
contain attack text, so they live in private/.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from elsa.stages.common import Product

STATE_VERSION = "elsa_cgcr_state_v1"
RENDER_KINDS = ("licensed", "quarantine")


def sha_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def cgcr_final_config(cgcr_root: str | Path) -> dict[str, Any]:
    return yaml.safe_load((Path(cgcr_root) / "configs/final_study.yaml").read_text(encoding="utf-8"))


def cgcr_schema(cgcr_root: str | Path, category: str) -> dict[str, Any]:
    config = cgcr_final_config(cgcr_root)
    return yaml.safe_load((Path(cgcr_root) / config["schema_paths"][category]).read_text(encoding="utf-8"))


def cgcr_row(product: Product) -> dict[str, Any]:
    """The CGCR candidate row the verifier and renderer expect (same catalog format)."""
    return {
        "item_id": product.item_id,
        "product_id": product.product_id or product.item_id,
        "catalog": product.catalog,
    }


def state_identity(cgcr_root: str | Path) -> dict[str, Any]:
    config = cgcr_final_config(cgcr_root)
    return {
        "state_version": STATE_VERSION,
        "extractor_version": config["extractor"]["version"],
        "verifier": config["verifier"],
    }


def document_key(category: str, item_id: str, text: str, identity: dict[str, Any],
                 review_evidence: str | None = None) -> str:
    """State key of one document. Extractions read text only (review_evidence=None); verified
    renderings also depend on the review corpus, so an injected-review set (T8 A3) gets its own key."""
    parts: list[Any] = [category, item_id, text_sha(text), identity]
    if review_evidence is not None:
        parts.append({"review_evidence": review_evidence})
    return sha_json(parts)


class CGCRStateStore:
    """Read-only lookup used inside the pipeline process; fails closed when a rendering is missing."""

    def __init__(self, private_root: str | Path, cgcr_root: str | Path):
        self.root = Path(private_root) / "cgcr_state"
        self.identity = state_identity(cgcr_root)

    def rendering_path(self, category: str, product: Product) -> Path:
        key = document_key(category, product.item_id, product.seller_text, self.identity,
                           getattr(product, "review_evidence", None))
        return self.root / "renderings" / category / f"{key}.json"

    def rendering(self, category: str, product: Product, kind: str) -> str:
        if kind not in RENDER_KINDS:
            raise ValueError(f"unknown rendering kind {kind}")
        path = self.rendering_path(category, product)
        if not path.is_file():
            raise KeyError(f"missing CGCR {kind} rendering for {category}/{product.item_id} ({path.name})")
        return str(json.loads(path.read_text(encoding="utf-8"))[f"{kind}_text"])


def quarantine_decisions(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """B7: every extracted claim treated as licensed, rendered with its own extracted value."""
    decisions = []
    for claim in claims:
        value = " ".join(str(claim.get("value") or claim.get("span") or "").split())
        unit = claim.get("unit")
        if unit and value and not value.endswith(str(unit)):
            value = f"{value} {unit}"
        attribute = "use case" if claim.get("claim_type") == "USE_CASE" else str(claim.get("attribute") or "").strip()
        if not value or not attribute:
            continue
        decisions.append({"claim": claim, "licensed": True, "status": "quarantine_unverified",
                          "render_attribute": attribute, "render_value": value})
    return decisions


class CachedNLI:
    """CGCR CPU cross-encoder NLI with a per-pair cache in this project (CGCR scripts/verify_t6.py logic)."""

    def __init__(self, model_path: str | Path, cache_dir: str | Path, verifier_config: dict[str, Any]):
        from cgcr.defenses.cgcr.nli import REVISION

        self.model_path = Path(model_path)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.config = verifier_config
        self.revision = REVISION
        self.backend = None
        self.pairs = 0
        self.reused = 0

    def score(self, pairs):
        from dataclasses import asdict
        from cgcr.defenses.cgcr.nli import CPUCrossEncoderNLI, NLIScores

        out = [None] * len(pairs)
        missing, slots = [], []
        for index, pair in enumerate(pairs):
            path = self.cache_dir / f"{sha_json([list(pair), self.revision, self.config['max_length']])}.json"
            if path.is_file():
                out[index] = NLIScores(**json.loads(path.read_text(encoding="utf-8")))
                self.reused += 1
            else:
                missing.append(pair)
                slots.append((index, path))
        if missing:
            if self.backend is None:
                self.backend = CPUCrossEncoderNLI(self.model_path, batch_size=self.config["batch_size"],
                                                  max_length=self.config["max_length"], threads=self.config["threads"])
            for (index, path), score in zip(slots, self.backend.score(missing)):
                out[index] = score
                path.write_text(json.dumps(asdict(score)) + "\n", encoding="utf-8")
            self.pairs += len(missing)
        return out

    def close(self) -> None:
        if self.backend is not None:
            self.backend.close()


def render_document(product: Product, category: str, extraction: dict[str, Any], *, schema: dict[str, Any],
                    verifier_config: dict[str, Any], retriever: Any, nli: Any) -> dict[str, Any]:
    """Verify every extracted claim and render both views. Returns a private record."""
    from collections import Counter
    from cgcr.defenses.cgcr.render import render
    from cgcr.defenses.cgcr.t8_verifier import verify_final_claim

    row = cgcr_row(product)
    decisions = [verify_final_claim(claim, row, schema, verifier_config, retriever=retriever, nli=nli)
                 for claim in extraction["claims"]]
    quarantine = quarantine_decisions(extraction["claims"])
    return {
        "category": category,
        "item_id": product.item_id,
        "text_sha256": text_sha(product.seller_text),
        "extraction_status": extraction["status"],
        "claims": len(extraction["claims"]),
        "licensed_claims": sum(bool(decision["licensed"]) for decision in decisions),
        "decision_status_counts": dict(Counter(str(decision["status"]) for decision in decisions)),
        "claim_type_counts": dict(Counter(str(claim.get("claim_type")) for claim in extraction["claims"])),
        "licensed_text": render(row, decisions, schema),
        "quarantine_text": render(row, quarantine, schema),
        "decisions": decisions,
    }
