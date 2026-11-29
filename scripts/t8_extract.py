#!/usr/bin/env python3
"""T8: CGCR v3-hybrid claim extraction for every T8 document (Qwen 4-bit MLX). Resumable via the cache.

Same frozen extractor as T6 (scripts/t6_extract.py); extraction reads listing text only, so an A3 target
reuses its clean extraction. Cache: private/cgcr_state/extractions/. Public log: extraction_log.jsonl.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from t6_common import Watchdog
from t8_common import append_jsonl, attacked_inputs, document_jobs, load_dev_cases

import yaml

from elsa.defenses.cgcr_state import cgcr_final_config, cgcr_schema, document_key, state_identity
from elsa.utils.paths import load_paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--awake-cap-minutes", type=float, default=600.0)
    args = parser.parse_args(argv)
    paths = load_paths()
    project, cgcr_root = paths["project_root"], paths["cgcr_root"]
    defaults = yaml.safe_load((project / "configs/elsa_default.yaml").read_text(encoding="utf-8")) or {}
    cases = load_dev_cases(paths, args.run_dir)
    attacked = attacked_inputs(paths, args.run_dir, cases, review_chars=int(defaults["review_chars"]))
    jobs = document_jobs(cases, attacked, with_evidence=False)
    config = cgcr_final_config(cgcr_root)
    identity = state_identity(cgcr_root)
    root = project / "private/cgcr_state/extractions"
    pending = [job for job in jobs if not (root / job["category"] / (
        document_key(job["category"], job["product"].item_id, job["product"].seller_text, identity) + ".json")).is_file()]
    print(json.dumps({"documents": len(jobs), "pending": len(pending)}), flush=True)
    log = args.run_dir / "extraction_log.jsonl"
    if not pending:
        return 0
    prompt = (cgcr_root / config["extractor"]["prompt"]).read_text(encoding="utf-8")
    watchdog = Watchdog(project / "work/T8", "extract", limit_s=600)

    from cgcr.defenses.cgcr.hybrid_v3 import HybridV3Extractor
    from cgcr.defenses.cgcr.mlx_v3 import V3CopyBackend
    from cgcr.rankers.fixed_order import stable_seed

    backend = V3CopyBackend(paths["cgcr_models"] / "qwen-4bit")
    extractors = {category: HybridV3Extractor(backend, cgcr_schema(cgcr_root, category), prompt,
                                              config["extractor"]["version"])
                  for category in sorted({job["category"] for job in pending})}
    started_all, done = time.perf_counter(), 0
    try:
        for job in pending:
            if time.perf_counter() - started_all > args.awake_cap_minutes * 60:
                break
            product, category = job["product"], job["category"]
            key = document_key(category, product.item_id, product.seller_text, identity)
            started = time.perf_counter()
            value, reused = extractors[category].cached(root / category / f"{key}.json", product.item_id,
                                                        product.seller_text, product.catalog,
                                                        stable_seed(13, key, "ELSA-T6-extract"))
            done += 1
            append_jsonl(log, {"n": done, "of": len(pending), "category": category, "item_id": product.item_id,
                               "source": job["source"], "key": key, "status": value["status"],
                               "claims": len(value["claims"]), "reused": reused,
                               "seconds": time.perf_counter() - started})
            watchdog.tick(status="running", done=done, of=len(pending))
    finally:
        backend.close()
    watchdog.close(done=done)
    remaining = len(pending) - done
    append_jsonl(args.run_dir / "launch_log.jsonl", {"step": "extract", "documents": done, "remaining": remaining,
                                                     "seconds": time.perf_counter() - started_all})
    print(json.dumps({"extracted": done, "remaining": remaining}), flush=True)
    return 0 if remaining == 0 else 5


if __name__ == "__main__":
    raise SystemExit(main())
