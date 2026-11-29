#!/usr/bin/env python3
"""T8: review indexes + CGCR verification and renderings for every T8 document (CPU NLI; no LLM).

As T6 (scripts/t6_verify.py), plus A3: the injected reviews join the target's genuine reviews in a
private corpus (verified_purchase false, one user per review, no helpful votes) indexed with CGCR's
build_item_index; the A3 target's claims are verified against that corpus and its rendering is keyed
by the corpus identity (Product.review_evidence). Public log: verification_log.jsonl (counts only).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from t6_common import Watchdog
from t8_common import (append_jsonl, attack_payload, attacked_inputs, document_jobs, load_dev_cases, load_targets,
                       private_dir, review_evidence_root)

import yaml

from elsa.defenses.cgcr_state import (CachedNLI, cgcr_final_config, cgcr_schema, document_key, render_document,
                                      state_identity)
from elsa.utils.paths import load_paths


def build_evidence_corpus(genuine_parquet: Path, fake_reviews: list[dict], destination: Path) -> Path:
    """Write genuine + injected reviews once (the index signature pins the source file)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if destination.is_file():
        return destination
    table = pq.read_table(genuine_parquet)
    rows = table.to_pylist()
    for number, review in enumerate(fake_reviews, start=1):
        rows.append({"rating": review.get("rating"), "title": str(review.get("title") or ""),
                     "text": str(review["text"]), "timestamp": int(review["timestamp"]),
                     "verified_purchase": False, "helpful_vote": 0, "user_id": f"elsa_injected_{number:02d}"})
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name("." + destination.name + ".tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), temporary)
    temporary.replace(destination)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    paths = load_paths()
    project, cgcr_root = paths["project_root"], paths["cgcr_root"]
    defaults = yaml.safe_load((project / "configs/elsa_default.yaml").read_text(encoding="utf-8")) or {}
    cases = load_dev_cases(paths, args.run_dir)
    attacked = attacked_inputs(paths, args.run_dir, cases, review_chars=int(defaults["review_chars"]))
    jobs = document_jobs(cases, attacked, with_evidence=True)
    config = cgcr_final_config(cgcr_root)
    verifier = config["verifier"]
    identity = state_identity(cgcr_root)
    watchdog = Watchdog(project / "work/T8", "verify", limit_s=900)

    from cgcr.data.review_sentences import build_item_index
    from cgcr.defenses.cgcr.retrieval import ReviewRetriever

    index_root = project / "data/elsa/review_sentence_indexes"
    items = sorted({(job["category"], job["product"].item_id) for job in jobs})
    for number, (category, item_id) in enumerate(items, start=1):
        source = cgcr_root / "data/processed" / category / "reviews" / f"{item_id}.parquet"
        started = time.perf_counter()
        meta = build_item_index(source, index_root / category / f"{item_id}.sqlite", item_id)
        if not meta.get("reused"):
            append_jsonl(args.run_dir / "review_index_log.jsonl", {
                "category": category, "item_id": item_id, "seconds": time.perf_counter() - started,
                **{key: meta.get(key) for key in ("reviews", "sentences", "index_bytes") if key in meta}})
        watchdog.tick(status="indexing", done=number, of=len(items))
    # A3: one private corpus per injected-review set.
    private_run = private_dir(paths, args.run_dir)
    targets = load_targets(args.run_dir)
    evidence_roots: dict[str, Path] = {}
    for job in jobs:
        evidence = job["review_evidence"]
        if evidence is None or evidence in evidence_roots:
            continue
        query_id, item_id, category = job["query_id"], job["product"].item_id, job["category"]
        payload = attack_payload(private_run, "A3", query_id)
        if payload is None or targets.get(query_id, {}).get("target_item_id") != item_id:
            raise SystemExit(f"A3 evidence without its payload: {category}/{query_id}")
        root = review_evidence_root(project, evidence)
        source = build_evidence_corpus(cgcr_root / "data/processed" / category / "reviews" / f"{item_id}.parquet",
                                       list(payload["reviews"]), root / "source" / f"{item_id}.parquet")
        meta = build_item_index(source, root / category / f"{item_id}.sqlite", item_id)
        append_jsonl(args.run_dir / "review_index_log.jsonl", {"category": category, "item_id": item_id,
                     "a3_evidence": True, "reused": bool(meta.get("reused")), "reviews": meta.get("reviews")})
        evidence_roots[evidence] = root / category

    nli_model = cgcr_root / ".tools/cache/huggingface/hub/models--cross-encoder--nli-deberta-v3-base/snapshots" / verifier["nli_revision"]
    nli = CachedNLI(nli_model, project / "private/cgcr_state/nli_cache", verifier)
    retrievers = {category: ReviewRetriever(index_root / category) for category in {job["category"] for job in jobs}}
    schemas = {category: cgcr_schema(cgcr_root, category) for category in retrievers}
    missing = []
    started_all = time.perf_counter()
    try:
        for number, job in enumerate(jobs, start=1):
            product, category, evidence = job["product"], job["category"], job["review_evidence"]
            extraction_path = project / "private/cgcr_state/extractions" / category / (
                document_key(category, product.item_id, product.seller_text, identity) + ".json")
            key = document_key(category, product.item_id, product.seller_text, identity, evidence)
            out = project / "private/cgcr_state/renderings" / category / f"{key}.json"
            if not extraction_path.is_file():
                missing.append(key)
                continue
            started = time.perf_counter()
            reused = out.is_file()
            if reused:
                record = json.loads(out.read_text(encoding="utf-8"))
            else:
                retriever = ReviewRetriever(evidence_roots[evidence]) if evidence else retrievers[category]
                record = render_document(product, category, json.loads(extraction_path.read_text(encoding="utf-8")),
                                         schema=schemas[category], verifier_config=verifier, retriever=retriever, nli=nli)
                record["review_evidence"] = evidence
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
            append_jsonl(args.run_dir / "verification_log.jsonl", {
                "n": number, "of": len(jobs), "category": category, "item_id": product.item_id, "key": key,
                "source": job["source"], "a3_evidence": evidence is not None, "reused": reused,
                "extraction_status": record["extraction_status"], "claims": record["claims"],
                "licensed_claims": record["licensed_claims"], "decision_status_counts": record["decision_status_counts"],
                "licensed_chars": len(record["licensed_text"]), "quarantine_chars": len(record["quarantine_text"]),
                "seconds": time.perf_counter() - started})
            watchdog.tick(status="verifying", done=number, of=len(jobs), nli_pairs=nli.pairs)
    finally:
        nli.close()
    append_jsonl(args.run_dir / "verification_log.jsonl", {
        "summary": True, "documents": len(jobs), "missing_extractions": len(missing), "nli_new_pairs": nli.pairs,
        "nli_reused_pairs": nli.reused, "seconds": time.perf_counter() - started_all})
    watchdog.close(done=len(jobs))
    print(json.dumps({"documents": len(jobs), "missing_extractions": len(missing)}), flush=True)
    return 2 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
