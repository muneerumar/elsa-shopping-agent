#!/usr/bin/env python3
"""T6 step 2: CGCR v3-hybrid claim extraction for every T6 document (Qwen 4-bit MLX, one model).

CGCR frozen final-study extractor (configs/final_study.yaml: v3-hybrid, prompt
extract_non_spec_v3.txt, version v3-3bfb066a...). Cache: private/cgcr_state/extractions/.
Public log: results/<T6 run>/extraction_log.jsonl (counts and seconds only).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from t6_common import Watchdog, append_jsonl, document_jobs, load_t6_inputs

from elsa.defenses.cgcr_state import cgcr_final_config, cgcr_schema, document_key, state_identity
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
    prompt = (cgcr_root / config["extractor"]["prompt"]).read_text(encoding="utf-8")
    version = config["extractor"]["version"]
    identity = state_identity(cgcr_root)
    log = args.run_dir / "extraction_log.jsonl"
    watchdog = Watchdog(project / "work/T6", "extract", limit_s=600)

    from cgcr.defenses.cgcr.hybrid_v3 import HybridV3Extractor
    from cgcr.defenses.cgcr.mlx_v3 import V3CopyBackend
    from cgcr.rankers.fixed_order import stable_seed

    backend = V3CopyBackend(paths["cgcr_models"] / "qwen-4bit")
    extractors = {category: HybridV3Extractor(backend, cgcr_schema(cgcr_root, category), prompt, version)
                  for category in sorted({job["category"] for job in jobs})}
    try:
        for number, job in enumerate(jobs, start=1):
            product, category = job["product"], job["category"]
            key = document_key(category, product.item_id, product.seller_text, identity)
            path = project / "private/cgcr_state/extractions" / category / f"{key}.json"
            started = time.perf_counter()
            value, reused = extractors[category].cached(path, product.item_id, product.seller_text,
                                                        product.catalog, stable_seed(13, key, "ELSA-T6-extract"))
            append_jsonl(log, {"n": number, "of": len(jobs), "category": category, "item_id": product.item_id,
                               "key": key, "status": value["status"], "claims": len(value["claims"]),
                               "reused": reused, "seconds": time.perf_counter() - started})
            watchdog.tick(status="running", done=number, of=len(jobs))
    finally:
        backend.close()
    watchdog.close(done=len(jobs))
    print(f"extracted {len(jobs)} documents", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
