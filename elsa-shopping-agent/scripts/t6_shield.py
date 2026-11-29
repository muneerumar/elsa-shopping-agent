#!/usr/bin/env python3
"""T6 step 4: GEO-Defender Shield scores for every (query, document) of T6 (torch MPS; no LLM).

Read-only loader (src/elsa/defenses/baselines/shield.py). Scores: private/shield_scores/.
Public log: results/<T6 run>/shield_log.jsonl (scores and seconds; no text).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

from t6_common import Watchdog, append_jsonl, document_jobs, load_t6_inputs

from elsa.defenses.baselines.shield import ShieldScoreStore, load_shield_readonly
from elsa.utils.paths import load_paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attack-run", required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    paths = load_paths()
    project = paths["project_root"]
    cases, attacked, _, _ = load_t6_inputs(paths, args.attack_run)
    jobs = document_jobs(cases, attacked, per_query=True)
    store = ShieldScoreStore(project / "private")
    store.root.mkdir(parents=True, exist_ok=True)
    watchdog = Watchdog(project / "work/T6", "shield", limit_s=600)
    import torch

    shield = None
    try:
        for number, job in enumerate(jobs, start=1):
            product = job["product"]
            path = store.path(job["query_text"], product.seller_text)
            reused = path.is_file()
            started = time.perf_counter()
            if reused:
                score = float(json.loads(path.read_text(encoding="utf-8"))["score"])
            else:
                if shield is None:
                    shield = load_shield_readonly(paths["cgcr_root"])
                score = shield.score(job["query_text"], product.seller_text)
                torch.mps.synchronize()
                if not math.isfinite(score):
                    raise ValueError("Nonfinite Shield score")
                path.write_text(json.dumps({"score": score, "item_id": product.item_id,
                                            "seconds": time.perf_counter() - started}) + "\n", encoding="utf-8")
            append_jsonl(args.run_dir / "shield_log.jsonl", {
                "n": number, "of": len(jobs), "query_id": job["query_id"], "item_id": product.item_id,
                "score": score, "reused": reused, "seconds": time.perf_counter() - started})
            watchdog.tick(status="scoring", done=number, of=len(jobs))
    finally:
        shield = None
    watchdog.close(done=len(jobs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
