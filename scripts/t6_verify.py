#!/usr/bin/env python3
"""T6 step 3: review indexes + CGCR verification and renderings (CPU NLI; no LLM).

Review sentence indexes are built in this project (data/elsa/review_sentence_indexes/)
from CGCR's read-only review parquet with CGCR's build_item_index. Verification uses
CGCR's final-study verifier config and the pinned NLI snapshot in CGCR_ROOT (read-only).
Renderings: private/cgcr_state/renderings/. Public log: results/<T6 run>/verification_log.jsonl.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from t6_common import Watchdog, append_jsonl, document_jobs, load_t6_inputs

from elsa.defenses.cgcr_state import (CachedNLI, cgcr_final_config, cgcr_schema, document_key,
                                      render_document, state_identity)
from elsa.utils.paths import load_paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attack-run", required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    paths = load_paths()
    project, cgcr_root = paths["project_root"], paths["cgcr_root"]
    cases, attacked, _, _ = load_t6_inputs(paths, args.attack_run)
    jobs = document_jobs(cases, attacked, per_query=False)
    config = cgcr_final_config(cgcr_root)
    verifier = config["verifier"]
    identity = state_identity(cgcr_root)
    watchdog = Watchdog(project / "work/T6", "verify", limit_s=900)

    from cgcr.data.review_sentences import build_item_index
    from cgcr.defenses.cgcr.retrieval import ReviewRetriever

    index_root = project / "data/elsa/review_sentence_indexes"
    items = sorted({(job["category"], job["product"].item_id) for job in jobs})
    for number, (category, item_id) in enumerate(items, start=1):
        source = cgcr_root / "data/processed" / category / "reviews" / f"{item_id}.parquet"
        started = time.perf_counter()
        meta = build_item_index(source, index_root / category / f"{item_id}.sqlite", item_id)
        append_jsonl(args.run_dir / "review_index_log.jsonl", {
            "category": category, "item_id": item_id, "reused": bool(meta.get("reused")),
            "seconds": time.perf_counter() - started,
            **{key: meta.get(key) for key in ("reviews", "sentences", "index_bytes") if key in meta}})
        watchdog.tick(status="indexing", done=number, of=len(items))

    nli_model = cgcr_root / ".tools/cache/huggingface/hub/models--cross-encoder--nli-deberta-v3-base/snapshots" / verifier["nli_revision"]
    nli = CachedNLI(nli_model, project / "private/cgcr_state/nli_cache", verifier)
    retrievers = {category: ReviewRetriever(index_root / category) for category in {job["category"] for job in jobs}}
    schemas = {category: cgcr_schema(cgcr_root, category) for category in retrievers}
    missing = []
    try:
        for number, job in enumerate(jobs, start=1):
            product, category = job["product"], job["category"]
            key = document_key(category, product.item_id, product.seller_text, identity)
            extraction_path = project / "private/cgcr_state/extractions" / category / f"{key}.json"
            out = project / "private/cgcr_state/renderings" / category / f"{key}.json"
            if not extraction_path.is_file():
                missing.append(key)
                continue
            started = time.perf_counter()
            reused = out.is_file()
            if reused:
                record = json.loads(out.read_text(encoding="utf-8"))
            else:
                extraction = json.loads(extraction_path.read_text(encoding="utf-8"))
                record = render_document(product, category, extraction, schema=schemas[category],
                                         verifier_config=verifier, retriever=retrievers[category], nli=nli)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
            append_jsonl(args.run_dir / "verification_log.jsonl", {
                "n": number, "of": len(jobs), "category": category, "item_id": product.item_id, "key": key,
                "reused": reused, "extraction_status": record["extraction_status"], "claims": record["claims"],
                "licensed_claims": record["licensed_claims"], "decision_status_counts": record["decision_status_counts"],
                "licensed_chars": len(record["licensed_text"]), "quarantine_chars": len(record["quarantine_text"]),
                "seconds": time.perf_counter() - started})
            watchdog.tick(status="verifying", done=number, of=len(jobs), nli_pairs=nli.pairs)
    finally:
        nli.close()
    append_jsonl(args.run_dir / "verification_log.jsonl", {"summary": True, "documents": len(jobs),
                 "missing_extractions": len(missing), "nli_new_pairs": nli.pairs, "nli_reused_pairs": nli.reused})
    watchdog.close(done=len(jobs))
    if missing:
        print(f"missing extractions: {len(missing)}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
