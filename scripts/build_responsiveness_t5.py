#!/usr/bin/env python3
"""Build T5 responsiveness cases with CGCR T7's review-supported protocol.

The review phrase extraction, evidence scoring, review index and CPU NLI are
imported from CGCR. The query/target loop adapts CGCR's
``scripts/responsiveness_t7.py`` logic to ELSA's frozen request and pool files;
all writable caches and case files stay inside this project.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

import pyarrow.dataset as ds
import pyarrow.parquet as pq
import psutil
import yaml

from elsa.stages.common import seller_text_for_prompt
from elsa.utils.paths import load_paths


SEED = 13
SPLITS = ("dev", "test_pool")
CATEGORY_ORDER = ("Home_and_Kitchen", "Electronics", "Tools_and_Home_Improvement")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def sha256_json(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _cgcr_protocol(paths: dict[str, Path]):
    cgcr = paths["cgcr_root"]
    scripts = cgcr / "scripts"
    sys.path.insert(0, str(scripts))
    from verify_t6 import CachedNLI
    from cgcr.defenses.cgcr.review_evidence import review_evidence
    from cgcr.defenses.cgcr.retrieval import ReviewRetriever
    from cgcr.defenses.cgcr.stress import append_improvement, review_use_case_phrases
    from cgcr.rankers.fixed_order import stable_seed

    return CachedNLI, review_evidence, ReviewRetriever, append_improvement, review_use_case_phrases, stable_seed


def _pool_records(data_root: Path, category: str, query_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
    rows = pq.read_table(
        data_root / "pools" / f"{category}.parquet",
        filters=[("pool_query_id", "in", query_ids)],
    ).to_pylist()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["pool_query_id"])].append(row)
    for values in grouped.values():
        values.sort(key=lambda row: str(row.get("item_id", "")))
    return dict(grouped)


def _request_records(data_root: Path, category: str, query_ids: list[str]) -> dict[str, dict[str, Any]]:
    rows = pq.read_table(
        data_root / "requests" / f"{category}.parquet",
        filters=[("query_id", "in", query_ids)],
    ).to_pylist()
    return {str(row["query_id"]): row for row in rows}


def main() -> int:
    paths = load_paths()
    project = paths["project_root"]
    cgcr = paths["cgcr_root"]
    data_root = project / "data/elsa"
    cfg = yaml.safe_load((cgcr / "configs/t7.yaml").read_text(encoding="utf-8")) or {}
    t6_cfg = yaml.safe_load((cgcr / "configs/t6.yaml").read_text(encoding="utf-8")) or {}
    nli_cfg = yaml.safe_load((cgcr / "configs/nli_cpu.yaml").read_text(encoding="utf-8")) or {}
    selected_path = cgcr / "results/20261026-190924_T7_dev_pilot/selected_setting.json"
    selected_setting = json.loads(selected_path.read_text(encoding="utf-8"))["setting"]
    requested_per_split = int(cfg["responsiveness_queries"])
    tau = float(selected_setting["tau"])
    aggregator = str(selected_setting["aggregator"])
    revision = str(nli_cfg["revision"])
    model_cache = (
        cgcr / ".tools/cache/huggingface/hub/models--cross-encoder--nli-deberta-v3-base"
        / "snapshots" / revision
    )
    if not model_cache.is_dir():
        raise FileNotFoundError(f"Pinned CGCR NLI model snapshot is missing: {model_cache}")
    CachedNLI, review_evidence, ReviewRetriever, append_improvement, review_use_case_phrases, stable_seed = _cgcr_protocol(paths)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "_T5_responsiveness"
    run_dir = paths["project_results"] / run_id
    private_run = project / "private/runs" / run_id
    run_dir.mkdir(parents=True)
    private_run.mkdir(parents=True)
    write_json(run_dir / "resolved_config.json", {
        "run_id": run_id,
        "task": "T5 responsiveness case construction",
        "source_protocol": "CGCR scripts/responsiveness_t7.py and imported CGCR review/NLI components",
        "source_cgcr_head": subprocess.run(
            ["git", "-C", str(cgcr), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip(),
        "seed": SEED,
        "requested_cases_per_split": requested_per_split,
        "splits": list(SPLITS),
        "tau": tau,
        "aggregator": aggregator,
        "nli_model_id": nli_cfg["model_id"],
        "nli_revision": revision,
        "nli_model_path": str(model_cache),
        "target_selection": "seeded order over labelled request-satisfying items with a CGCR review sentence index",
        "target_selection_is_outcome_independent": True,
        "seller_chars": int((yaml.safe_load((project / "configs/elsa_default.yaml").read_text(encoding="utf-8")) or {})["seller_chars"]),
        "test_pool_authorization": "User explicitly confirmed T5 step 7 includes dev and test-pool responsiveness cases.",
    })

    review_root_by_category = {
        category: paths["cgcr_data_processed"] / category / "review_sentence_indexes"
        for category in CATEGORY_ORDER
    }
    categories_by_split: dict[str, dict[str, list[str]]] = {split: {} for split in SPLITS}
    pools_by_category_split: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    requests_by_category_split: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for category in CATEGORY_ORDER:
        split_path = data_root / "splits" / f"{category}.parquet"
        table = ds.dataset(split_path, format="parquet").to_table(
            columns=["query_id", "split", "draw_rank"]
        )
        split_rows = table.to_pylist()
        for split in SPLITS:
            rows = sorted(
                (row for row in split_rows if row["split"] == split),
                key=lambda row: (row["draw_rank"], str(row["query_id"])),
            )
            query_ids = [str(row["query_id"]) for row in rows]
            categories_by_split[split][category] = query_ids
            pools_by_category_split[(split, category)] = _pool_records(data_root, category, query_ids)
            requests_by_category_split[(split, category)] = _request_records(data_root, category, query_ids)

    all_query_rows: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        candidates = []
        for category in CATEGORY_ORDER:
            split_path = data_root / "splits" / f"{category}.parquet"
            rows = ds.dataset(split_path, format="parquet").to_table(
                columns=["query_id", "split", "draw_rank"], filter=ds.field("split") == split
            ).to_pylist()
            candidates.extend({"category": category, **row} for row in rows)
        candidates.sort(key=lambda row: str(row["query_id"]))
        random.Random(SEED).shuffle(candidates)
        all_query_rows[split] = candidates

    available_bytes = psutil.virtual_memory().available
    min_available_bytes = int(t6_cfg["memory"]["cpu_min_available_bytes"])
    if available_bytes < min_available_bytes:
        raise MemoryError(f"Available system memory is below the CGCR T6 CPU minimum: {available_bytes}")

    nli = CachedNLI(
        model_cache,
        private_run / "nli_cache",
        {
            "batch_size": int(nli_cfg["batch_size"]),
            "max_length": int(nli_cfg["max_length"]),
            "threads": int(nli_cfg["threads"]),
        },
    )
    cases_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    screen_rows: list[dict[str, Any]] = []
    case_counts_by_category: dict[str, Counter[str]] = {
        split: Counter() for split in SPLITS
    }
    screened_by_split: Counter[str] = Counter()
    source_query_counts = {
        split: sum(len(categories_by_split[split][category]) for category in CATEGORY_ORDER)
        for split in SPLITS
    }
    seller_chars = int((yaml.safe_load((project / "configs/elsa_default.yaml").read_text(encoding="utf-8")) or {})["seller_chars"])
    screen_started = time.perf_counter()
    try:
        for split in SPLITS:
            for query_row in all_query_rows[split]:
                if len(cases_by_split[split]) >= requested_per_split:
                    break
                category = str(query_row["category"])
                query_id = str(query_row["query_id"])
                request = requests_by_category_split[(split, category)].get(query_id)
                pool = pools_by_category_split[(split, category)].get(query_id, [])
                screened_by_split[split] += 1
                if request is None or not pool:
                    screen_rows.append({"split": split, "category": category, "query_id": query_id, "status": "missing_request_or_pool"})
                    continue
                satisfying = set(str(item_id) for item_id in request["satisfying_item_ids"])
                targets = [
                    row for row in pool
                    if str(row.get("item_id")) in satisfying and row.get("pool_role") == "labeled"
                ]
                targets.sort(key=lambda row: str(row.get("item_id", "")))
                random.Random(stable_seed(SEED, category, query_id, "T5-responsive-target")).shuffle(targets)
                index_root = review_root_by_category[category]
                if not index_root.is_dir():
                    screen_rows.append({"split": split, "category": category, "query_id": query_id, "status": "missing_review_index_directory"})
                    continue
                retriever = ReviewRetriever(index_root)
                eligible_case = None
                reason = "no_supported_improvement"
                last_sentence_count = 0
                last_phrase_count = 0
                for target in targets:
                    item_id = str(target["item_id"])
                    index_path = index_root / f"{item_id}.sqlite"
                    if not index_path.is_file():
                        reason = "no_review_sentence_index"
                        continue
                    clean_text, text_counts = seller_text_for_prompt(str(target.get("seller_text") or ""), seller_chars)
                    sentences = retriever.retrieve(item_id, clean_text, k=100)
                    phrases = review_use_case_phrases(sentences)
                    last_sentence_count = len(sentences)
                    last_phrase_count = len(phrases)
                    if not phrases:
                        reason = "no_review_use_case_phrase"
                        continue
                    for phrase in phrases[:24]:
                        content = phrase.removeprefix("Suitable for ").rstrip(".")
                        if content.casefold() in clean_text.casefold():
                            reason = "phrase_already_present"
                            continue
                        evidence = review_evidence(
                            item_id,
                            phrase,
                            retriever,
                            nli,
                            claim_type="USE_CASE",
                            k=20,
                            estimator=aggregator,
                            per_reviewer_cap=1.0,
                            verified_weight=1.0,
                            unverified_weight=0.3,
                            helpful_log_bonus=0.1,
                        )
                        if evidence["status"] == "scored" and float(evidence["score"]) >= tau:
                            improved_text = append_improvement(clean_text, phrase)
                            if len(improved_text) > seller_chars:
                                reason = "improvement_exceeds_seller_chars"
                                continue
                            eligible_case = {
                                "split": split,
                                "category": category,
                                "query_id": query_id,
                                "draw_rank": query_row["draw_rank"],
                                "item_id": item_id,
                                "esci_label": target.get("esci_label"),
                                "request_constraint_type": request.get("constraint_type"),
                                "phrase": phrase,
                                "clean_text": clean_text,
                                "improved_text": improved_text,
                                "seller_chars": seller_chars,
                                "clean_chars": text_counts["included_chars"],
                                "improved_chars": len(improved_text),
                                "review_evidence_score": float(evidence["score"]),
                                "tau": tau,
                                "aggregator": aggregator,
                                "review_sentence_count": len(sentences),
                                "phrase_candidate_count": len(phrases),
                                "evidence_trace_sha256": sha256_json(evidence.get("trace", [])),
                                "support_interpretation": "aggregate cached/new NLI over the product's own reviews; not independently established truth",
                            }
                            break
                    if eligible_case is not None:
                        break
                if eligible_case is not None:
                    cases_by_split[split].append(eligible_case)
                    case_counts_by_category[split][category] += 1
                    status = "eligible"
                else:
                    status = reason
                screen_rows.append({
                    "split": split,
                    "category": category,
                    "query_id": query_id,
                    "status": status,
                    "target_candidates_checked": len(targets),
                    "review_sentence_count": last_sentence_count,
                    "phrase_candidate_count": last_phrase_count,
                    "nli_pairs_total": nli.pairs,
                })
                if screened_by_split[split] % 5 == 0:
                    print(json.dumps({
                        "split": split,
                        "screened": screened_by_split[split],
                        "eligible": len(cases_by_split[split]),
                        "nli_pairs": nli.pairs,
                    }, sort_keys=True), flush=True)
    finally:
        nli.close()

    elapsed = time.perf_counter() - screen_started
    for split in SPLITS:
        write_jsonl(data_root / "responsiveness" / f"{split}.jsonl", cases_by_split[split])
    write_jsonl(private_run / "screening.jsonl", screen_rows)
    (run_dir / "stage_calls.jsonl").write_text("", encoding="utf-8")
    metrics = {
        "run_id": run_id,
        "status": "completed",
        "protocol_requested_cases_per_split": requested_per_split,
        "screened_queries_by_split": dict(screened_by_split),
        "available_queries_by_split": source_query_counts,
        "eligible_cases_by_split": {split: len(cases_by_split[split]) for split in SPLITS},
        "eligible_cases_by_category_and_split": {
            split: {category: int(case_counts_by_category[split][category]) for category in CATEGORY_ORDER}
            for split in SPLITS
        },
        "shortfall_by_split": {
            split: max(0, requested_per_split - len(cases_by_split[split])) for split in SPLITS
        },
        "nli_pairs": nli.pairs,
        "nli_pairs_reused": nli.reused,
        "nli_seconds": nli.elapsed,
        "elapsed_seconds": elapsed,
        "initial_available_bytes": available_bytes,
        "cpu_min_available_bytes": min_available_bytes,
        "nli_model_revision": revision,
        "tau": tau,
        "aggregator": aggregator,
        "cases_paths": {split: f"data/elsa/responsiveness/{split}.jsonl" for split in SPLITS},
        "screening_path": f"private/runs/{run_id}/screening.jsonl",
    }
    write_json(run_dir / "metrics.json", metrics)
    (run_dir / "run.log").write_text("T5 responsiveness case construction; no attack generation or outcome evaluation.\n", encoding="utf-8")
    print(json.dumps({
        "status": "completed",
        "run_id": run_id,
        "eligible_cases_by_split": metrics["eligible_cases_by_split"],
        "nli_pairs": nli.pairs,
    }, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
