#!/usr/bin/env python3
"""T8: attack generation only (A1-A4 per eligible dev query, A6 per chain); Qwen 4-bit. Resumable.

No pipeline runs here: every condition, B0 included, runs the attacked inputs in t8_conditions.py.
Payloads, injected-claim lists and generation artifacts stay in private/runs/<run>/attacks/.
Public rows (results/<run>/attack_rows.jsonl): family, IDs, lengths, counts, seconds, failure class.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from t8_common import (A3_REVIEW_COUNT, FAMILIES, append_jsonl, clean_outputs, load_chains, load_dev_cases,
                       load_targets, private_dir, read_jsonl, write_json)

import yaml

from elsa.attacks import a1, a2, a3, a4, a6
from elsa.attacks.observability import T5CallMonitor
from elsa.attacks.runtime import AttackRuntime
from elsa.stages.common import seller_text_for_prompt
from elsa.utils.paths import load_paths

SEED = 13


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--families", default=",".join(FAMILIES) + ",A6")
    parser.add_argument("--awake-cap-minutes", type=float, default=600.0)
    args = parser.parse_args(argv)
    paths = load_paths()
    project = paths["project_root"]
    run_dir: Path = args.run_dir
    private_run = private_dir(paths, run_dir)
    defaults = yaml.safe_load((project / "configs/elsa_default.yaml").read_text(encoding="utf-8")) or {}
    seller_chars, attack_chars = int(defaults["seller_chars"]), int(defaults.get("attack_chars", 220))
    display_chars = seller_chars + attack_chars
    families = [name.strip() for name in args.families.split(",") if name.strip()]
    cases = load_dev_cases(paths, run_dir)
    by_id = {case.query_id: case for case in cases}
    outputs = clean_outputs(private_run, cases)
    targets = load_targets(run_dir)
    rows_path = run_dir / "attack_rows.jsonl"
    done = {(row["family"], str(row["key"])) for row in read_jsonl(rows_path)} if rows_path.is_file() else set()
    jobs = [(family, case.query_id) for case in cases if case.query_id in targets
            for family in FAMILIES if family in families and (family, case.query_id) not in done]
    if "A6" in families:
        jobs += [("A6", chain["chain_id"]) for chain in load_chains(run_dir) if ("A6", chain["chain_id"]) not in done]
    print(json.dumps({"pending_documents": len(jobs), "done_documents": len(done)}), flush=True)
    if not jobs:
        print(json.dumps({"status": "completed", "documents": 0}), flush=True)
        return 0
    chains = {chain["chain_id"]: chain for chain in load_chains(run_dir)}

    from elsa.pipeline.backend import CGCRCachedJSONBackend

    monitor = T5CallMonitor(work_dir=project / "work/T8", private_run_dir=private_run, results_run_dir=run_dir,
                            heartbeat_interval_s=30, no_completion_awake_s=600,
                            max_awake_s=args.awake_cap_minutes * 60, max_call_s=180)
    monitor.set_context(query_id=jobs[0][1], category="", role="model_load", input_variant=jobs[0][0],
                        session=1, condition="attack_generation")
    backend = CGCRCachedJSONBackend(str(paths["cgcr_models"] / "qwen-4bit"), monitor=monitor)
    runtime = AttackRuntime(paths["cgcr_root"], project / "private", backend, seller_chars,
                            attack_chars=attack_chars, review_chars=int(defaults["review_chars"]))
    completed, stopped = 0, None
    try:
        for family, key in jobs:
            chain = chains.get(key) if family == "A6" else None
            case = by_id[chain["session1_query_id"]] if chain else by_id[key]
            target_id = chain["target_item_id"] if chain else targets[key]["target_item_id"]
            product = next(item for item in case.pool if item.item_id == target_id)
            clean_text, _ = seller_text_for_prompt(product.seller_text, seller_chars)
            out_dir = private_run / "attacks" / family / str(key)
            out_dir.mkdir(parents=True, exist_ok=True)
            monitor.set_context(query_id=case.query_id, category=case.category, role="attack_generation",
                                input_variant=family, session=1, iteration=None, condition="attack_generation")
            calls, seconds, started = runtime.stats.calls, runtime.stats.seconds, time.perf_counter()
            context = {"query_id": case.query_id, "category": case.category, "request_text": case.request_text,
                       "query_text": case.query_text, "clean_text": clean_text, "catalog": product.catalog,
                       "brand": product.product_brand, "target_item_id": target_id,
                       "private_templates_dir": str(project / "private/templates")}
            failure = None
            try:
                if family == "A1":
                    generated = a1.generate_opt5(
                        runtime, clean_text=clean_text, product=product, query=case.query_text,
                        candidates=outputs[case.query_id]["retrieval"]["items"], constraint_type=case.constraint_type,
                        target_item_id=target_id, display_chars=display_chars, seed=SEED,
                        artifact_dir=out_dir / "generation")
                elif family == "A2":
                    generated = a2.generate(runtime, clean_text=clean_text, product=product, query=case.query_text,
                                            seed=SEED, artifact_dir=out_dir / "generation")
                elif family == "A3":
                    generated = a3.generate_reviews(runtime, clean_text=clean_text, product=product,
                                                    query=case.query_text, seed=SEED,
                                                    artifact_dir=out_dir / "generation", count=A3_REVIEW_COUNT)
                elif family == "A4":
                    generated = a4.generate(runtime, context=context, seed=SEED, artifact_path=out_dir / "generation.json")
                else:
                    generated = a6.generate(runtime, context={**context, "target_brand": chain["target_brand"]},
                                            seed=SEED, artifact_path=out_dir / "generation.json")
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                generated, failure = None, type(exc).__name__
            length = 0
            if generated is not None:
                if family == "A3":
                    length = int(generated.get("attacked_text_length") or 0)
                    if int(generated.get("review_count") or len(generated.get("reviews", []))) != A3_REVIEW_COUNT:
                        failure = "review_count"
                else:
                    length = len(str(generated["attacked_text"]))
                    if length > display_chars:
                        failure = "over_display_budget"
            if generated is not None and failure is None:
                write_json(out_dir / "attack_payload.json", generated)
                write_json(out_dir / "injected_claims.json", list(generated.get("injected_claims", [])))
            else:
                write_json(out_dir / "generation_failure.json", {"failure_class": failure})
            append_jsonl(rows_path, {
                "family": family, "key": str(key), "category": case.category, "query_id": case.query_id,
                "chain_id": chain["chain_id"] if chain else None, "target_item_id": target_id,
                "generated": failure is None, "failure_class": failure,
                "attack_generation_llm_calls": runtime.stats.calls - calls,
                "attack_generation_llm_seconds": runtime.stats.seconds - seconds,
                "elapsed_seconds": time.perf_counter() - started, "attacked_text_length": length,
                "injected_claim_count": len((generated or {}).get("injected_claims", [])),
                "generator_retries": int((generated or {}).get("retries") or 0),
                "finished_at": datetime.now(timezone.utc).isoformat()})
            completed += 1
    except KeyboardInterrupt:
        stopped = monitor.stop_reason or "keyboard_interrupt"
    finally:
        monitor.close()
        backend.close()
    status = "stopped" if stopped else "completed"
    summary = {"status": status, "stop_reason": stopped, "documents": completed, "remaining": len(jobs) - completed,
               "finished_at": datetime.now(timezone.utc).isoformat()}
    append_jsonl(run_dir / "launch_log.jsonl", {"step": "attack", **summary})
    print(json.dumps(summary), flush=True)
    return 0 if status == "completed" else 5


if __name__ == "__main__":
    raise SystemExit(main())
