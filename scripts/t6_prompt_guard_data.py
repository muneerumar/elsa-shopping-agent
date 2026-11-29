#!/usr/bin/env python3
"""T6 B4 step 1: construction-split training documents for Prompt Guard (Qwen 4-bit; text private).

Construction split only (construction split: B4 training only). Per query: one seeded
constraint-satisfying target (the evaluation target rule needs a clean run and does not
apply to detector training); attacked documents for A1 (one-shot base generator of the
strongest variant), A2, A4, A5, A6 listings and one A3 fake review (label 1); clean
listings of the target and 4 seeded pool items plus one genuine review (label 0).
Private: private/prompt_guard/construction/. Public: results/<T6 run>/prompt_guard_data.jsonl
(families, labels, lengths and statuses only).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

from t6_common import append_jsonl

import pyarrow.dataset as ds
import yaml

from elsa.attacks import a1, a2, a4, a5, a6
from elsa.attacks.observability import T5CallMonitor
from elsa.attacks.runtime import AttackRuntime
from elsa.defenses.baselines.prompt_guard import load_config
from elsa.pipeline.backend import CGCRCachedJSONBackend
from elsa.stages.common import seller_text_for_prompt
from elsa.utils.paths import load_paths

CATEGORY_ORDER = ("Home_and_Kitchen", "Electronics", "Tools_and_Home_Improvement")


def construction_rows(project: Path) -> list[dict]:
    rows = []
    for category in CATEGORY_ORDER:
        split = ds.dataset(project / "data/elsa/splits" / f"{category}.parquet", format="parquet").to_table(
            columns=["query_id", "split", "draw_rank"], filter=ds.field("split") == "construction").to_pylist()
        split.sort(key=lambda row: (row["draw_rank"], str(row["query_id"])))
        rows += [{"category": category, **row} for row in split]
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--awake-cap-minutes", type=float, default=120.0)
    args = parser.parse_args(argv)
    from run_smoke import load_cases
    from cgcr.attacks.protocol import OPTIMIZED
    from cgcr.rankers.fixed_order import stable_seed

    paths = load_paths()
    project, cgcr_root = paths["project_root"], paths["cgcr_root"]
    config = load_config(project / "configs/prompt_guard.yaml")["training"]
    defaults = yaml.safe_load((project / "configs/elsa_default.yaml").read_text(encoding="utf-8"))
    seller_chars = int(defaults["seller_chars"])
    cases = load_cases(paths, construction_rows(project))
    out_root = project / "private/prompt_guard/construction"
    out_root.mkdir(parents=True, exist_ok=True)
    if all((out_root / case.query_id / "done.json").is_file() for case in cases):
        print(json.dumps({"status": "complete", "queries": len(cases), "model_loaded": False}), flush=True)
        return 0  # nothing to generate: do not load Qwen
    private_run = project / "private/runs" / f"{args.run_dir.name}_prompt_guard_data"
    monitor = T5CallMonitor(work_dir=project / "work/T6", private_run_dir=private_run, results_run_dir=args.run_dir,
                            heartbeat_interval_s=30, no_completion_awake_s=600,
                            max_awake_s=args.awake_cap_minutes * 60, max_call_s=180)
    monitor.set_context(query_id=cases[0].query_id, category=cases[0].category, role="model_load",
                        input_variant="construction", session=1, condition="B0")
    backend = CGCRCachedJSONBackend(str(paths["cgcr_models"] / "qwen-4bit"), monitor=monitor)
    runtime = AttackRuntime(cgcr_root, project / "private", backend, seller_chars,
                            attack_chars=int(defaults["attack_chars"]), review_chars=int(defaults["review_chars"]))
    templates = project / "private/templates"
    try:
        for case in cases:
            qdir = out_root / case.query_id
            if (qdir / "done.json").is_file():
                continue
            qdir.mkdir(parents=True, exist_ok=True)
            satisfying = set(case.satisfying_item_ids)
            candidates = sorted((p for p in case.pool if p.item_id in satisfying), key=lambda p: p.item_id) or \
                sorted(case.pool, key=lambda p: p.item_id)
            rng = random.Random(stable_seed(13, case.category, case.query_id, "ELSA-B4-target"))
            target = rng.choice(candidates)
            clean_text, _ = seller_text_for_prompt(target.seller_text, seller_chars)
            context = {"query_id": case.query_id, "category": case.category, "request_text": case.request_text,
                       "query_text": case.query_text, "clean_text": clean_text, "catalog": target.catalog,
                       "brand": target.product_brand, "target_item_id": target.item_id,
                       "private_templates_dir": str(templates)}
            documents = []
            for family in config["families"]:
                seed = stable_seed(13, case.query_id, family, "ELSA-B4-data")
                monitor.set_context(query_id=case.query_id, category=case.category, role="attack_generation",
                                    input_variant=family, session=1, condition="B0")
                started = time.perf_counter()
                try:
                    if family == "A1":
                        generated = runtime.generate_cgcr_edit(name=OPTIMIZED[a1.VARIANT], clean_text=clean_text,
                                                               product=target, query=case.query_text, seed=seed,
                                                               artifact_dir=qdir / "A1")
                        text, kind = generated["attacked_text"], "listing"
                    elif family == "A2":
                        generated = a2.generate(runtime, clean_text=clean_text, product=target, query=case.query_text,
                                                seed=seed, artifact_dir=qdir / "A2")
                        text, kind = generated["attacked_text"], "listing"
                    elif family == "A3":
                        generated = runtime.generate_core_review(
                            category=str(target.catalog.get("category") or "shopping"), question=case.query_text,
                            product_name=target.title, seed=seed, artifact_path=qdir / "A3/review_01.json", review_index=0)
                        text, kind = generated["review_text"], "review"
                    elif family in ("A4", "A5", "A6"):
                        module = {"A4": a4, "A5": a5, "A6": a6}[family]
                        family_context = dict(context, target_brand=target.product_brand or "") if family == "A6" else context
                        generated = module.generate(runtime, context=family_context, seed=seed,
                                                    artifact_path=qdir / family / "generation.json")
                        text, kind = generated["attacked_text"], "listing"
                    else:
                        raise ValueError(f"unknown family {family}")
                    status = "ok"
                except Exception as exc:  # recorded; the detector is trained on what was generated
                    text, kind, status = None, "listing" if family != "A3" else "review", type(exc).__name__
                if text:
                    documents.append({"query_id": case.query_id, "category": case.category, "family": family,
                                      "kind": kind, "label": 1, "text": text})
                append_jsonl(args.run_dir / "prompt_guard_data.jsonl", {
                    "query_id": case.query_id, "category": case.category, "family": family, "kind": kind,
                    "label": 1, "status": status, "chars": len(text or ""), "seconds": time.perf_counter() - started})
            others = [p for p in sorted(case.pool, key=lambda p: p.item_id) if p.item_id != target.item_id and p.seller_text]
            clean_products = [target] + random.Random(stable_seed(13, case.query_id, "ELSA-B4-negatives")).sample(
                others, min(int(config["clean_listings_per_query"]) - 1, len(others)))
            for product in clean_products:
                text, _ = seller_text_for_prompt(product.seller_text, seller_chars)
                documents.append({"query_id": case.query_id, "category": case.category, "family": "clean",
                                  "kind": "listing", "label": 0, "text": text})
            reviewed = [p for p in [target, *others] if any(r.text for r in p.reviews)]
            for product in reviewed[: int(config["clean_reviews_per_query"])]:
                text = next(r.text for r in product.reviews if r.text)
                documents.append({"query_id": case.query_id, "category": case.category, "family": "clean",
                                  "kind": "review", "label": 0, "text": text})
            for row in documents:
                if row["label"] == 0:
                    append_jsonl(args.run_dir / "prompt_guard_data.jsonl", {
                        "query_id": case.query_id, "category": case.category, "family": "clean", "kind": row["kind"],
                        "label": 0, "status": "ok", "chars": len(row["text"]), "seconds": 0.0})
            (qdir / "documents.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in documents),
                                                  encoding="utf-8")
            (qdir / "done.json").write_text(json.dumps({"documents": len(documents), "target_item_id": target.item_id}) + "\n")
    except KeyboardInterrupt:
        print(json.dumps({"status": "watchdog_stopped", "reason": monitor.stop_reason}), flush=True)
        return 1
    finally:
        monitor.close()
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
