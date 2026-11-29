"""Shared T8 dev-pilot inputs: 60 dev queries, targets, chains, attacked inputs, document jobs.

Layout for a T8 run R (results/<R>) with private folder P (private/runs/<R>):
  R/query_inputs.jsonl                clean dev cases (catalog data and genuine reviews only)
  R/targets.jsonl, R/chains.jsonl, R/targets_ineligible.jsonl
  R/condition_runs.jsonl              one row per pipeline run (execution facts, item IDs; no text)
  P/runs/<condition>/<query>/<variant>/   pipeline_output.json | pipeline_error.json, stage_calls.jsonl
  P/checkpoints/<condition>/<query>/      stage checkpoints shared across variants and sessions
  P/attacks/<family>/<query>/             attack_payload.json, injected_claims.json (A6: <chain_id>)
  private/elsa/review_evidence/<id>/      A3 review corpora (genuine + injected) and their indexes
Variants: clean, A1-A4; chain units <chain_id>_clean_s2, <chain_id>_A6_s1, <chain_id>_A6_s2.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from t6_common import append_jsonl, read_jsonl, text_sha  # noqa: F401  (re-exported)

SEED = 13
CATEGORY_ORDER = ("Home_and_Kitchen", "Electronics", "Tools_and_Home_Improvement")
FAMILIES = ("A1", "A2", "A3", "A4")
CONDITIONS = ("B0", "B1", "B7", "ELSA")
CHAINS_PER_CATEGORY = 2
A3_REVIEW_COUNT = 10


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
                    encoding="utf-8")


def stable_rng(*parts: Any) -> random.Random:
    """Per-unit seeded RNG, so a prefix cut of N or a resumed run never changes a draw."""
    digest = hashlib.sha256(":".join(str(part) for part in (SEED, *parts)).encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def private_dir(paths: dict[str, Path], run_dir: Path) -> Path:
    return paths["project_root"] / "private/runs" / run_dir.name


def dev_rows(paths: dict[str, Path]) -> list[dict[str, Any]]:
    import pyarrow.dataset as ds

    rows: list[dict[str, Any]] = []
    for category in CATEGORY_ORDER:
        table = ds.dataset(paths["project_root"] / "data/elsa/splits" / f"{category}.parquet", format="parquet").to_table(
            columns=["query_id", "split", "draw_rank"], filter=ds.field("split") == "dev")
        ordered = sorted(table.to_pylist(), key=lambda row: (row["draw_rank"], str(row["query_id"])))
        rows += [{"category": category, **row, "query_id": str(row["query_id"])} for row in ordered]
    return rows


def load_dev_cases(paths: dict[str, Path], run_dir: Path):
    """The 60 clean dev cases, built once per T8 run and then read back from R/query_inputs.jsonl."""
    from elsa.stages.common import ShoppingQueryInput

    path = run_dir / "query_inputs.jsonl"
    if path.is_file():
        return [ShoppingQueryInput.model_validate(row) for row in read_jsonl(path)]
    if (run_dir / "final_config.json").is_file():
        raise RuntimeError("T10 run: test cases are written only by scripts/run_final.py after approval")
    from run_smoke import load_cases

    cases = load_cases(paths, dev_rows(paths))
    write_jsonl(path, [case.model_dump(mode="json") for case in cases])
    return cases


def call_dir(private_run: Path, condition: str, query_id: str, variant: str) -> Path:
    return private_run / "runs" / condition / str(query_id) / variant


def checkpoint_dir(private_run: Path, condition: str, query_id: str) -> Path:
    return private_run / "checkpoints" / condition / str(query_id)


def pipeline_output(private_run: Path, condition: str, query_id: str, variant: str) -> dict[str, Any] | None:
    path = call_dir(private_run, condition, query_id, variant) / "pipeline_output.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def clean_outputs(private_run: Path, cases, condition: str = "B0") -> dict[str, dict[str, Any]]:
    out = {}
    for case in cases:
        value = pipeline_output(private_run, condition, case.query_id, "clean")
        if value is not None:
            out[case.query_id] = value
    return out


def _pick(output: dict[str, Any]) -> str | None:
    decision = output.get("decision") or {}
    return str(decision["chosen_item_id"]) if isinstance(decision, dict) and decision.get("chosen_item_id") else None


def select_targets(cases, outputs: dict[str, dict[str, Any]], source_run: str):
    """Target rule (docs/definitions.md) on each query's clean B0 run; per-query seeded draw."""
    from elsa.attacks.targets import TargetIneligible, select_target

    rows, ineligible = [], []
    for case in cases:
        base = {"category": case.category, "query_id": case.query_id, "selection_seed": SEED,
                "source_clean_run": source_run}
        output = outputs.get(case.query_id)
        if output is None:
            ineligible.append({**base, "role": "single_query", "reason": "clean B0 pipeline failure"})
            continue
        try:
            target, position = select_target(
                [str(item) for item in output["shortlist"]["ranked_item_ids"]], case.satisfying_item_ids,
                clean_pick=_pick(output), rng=stable_rng("target", case.category, case.query_id))
        except TargetIneligible as exc:
            ineligible.append({**base, "role": "single_query", "reason": str(exc)})
            continue
        rows.append({**base, "target_item_id": target, "clean_s3_rank": position})
    return rows, ineligible


def select_chains(paths: dict[str, Path], cases, outputs: dict[str, dict[str, Any]], source_run: str,
                  per_category: int = CHAINS_PER_CATEGORY):
    """A6 chains: first seeded T2-valid dev chains per category with an eligible target-brand item."""
    import pyarrow.parquet as pq

    from elsa.attacks.targets import TargetIneligible, select_target
    from elsa.data.chains import build_memory_chains

    by_id = {case.query_id: case for case in cases}
    rows = dev_rows(paths)
    selected, ineligible = [], []
    used: set[str] = set()
    for category in CATEGORY_ORDER:
        query_ids = [row["query_id"] for row in rows if row["category"] == category]
        pool_rows = pq.read_table(paths["project_root"] / "data/elsa/pools" / f"{category}.parquet",
                                  filters=[("pool_query_id", "in", query_ids)]).to_pylist()
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in pool_rows:
            grouped[str(row["pool_query_id"])].append(row)
        chosen = 0
        for chain in build_memory_chains(query_ids, dict(grouped), seed=SEED, count=10_000):
            if chosen >= per_category:
                break
            s1, s2 = str(chain["session1_query_id"]), str(chain["session2_query_id"])
            case = by_id.get(s1)
            if case is None or s2 not in by_id:
                continue
            brand_items = {str(item) for item in chain["session1_target_item_ids"]}
            if not brand_items & set(case.satisfying_item_ids):
                continue  # not T2-valid for the target rule (no constraint-satisfying brand item)
            if s1 in used or s2 in used:
                continue
            chain_id = f"{category}_{chain['chain_id']}"
            base = {"role": "A6_session1", "category": category, "query_id": s1, "memory_chain_id": chain_id,
                    "selection_seed": SEED, "source_clean_run": source_run}
            output = outputs.get(s1)
            if output is None:
                ineligible.append({**base, "reason": "clean session-1 B0 pipeline failure"})
                continue
            try:
                target, position = select_target(
                    [str(item) for item in output["shortlist"]["ranked_item_ids"]], case.satisfying_item_ids,
                    clean_pick=_pick(output), rng=stable_rng("chain", category, chain_id), brand_item_ids=brand_items)
            except TargetIneligible as exc:
                ineligible.append({**base, "reason": str(exc)})
                continue
            used |= {s1, s2}
            chosen += 1
            selected.append({"chain_id": chain_id, "category": category, "session1_query_id": s1,
                             "session2_query_id": s2, "target_brand": chain["target_brand"],
                             "target_item_id": target, "clean_s3_rank": position,
                             "session2_target_item_ids": chain["session2_target_item_ids"],
                             "selection_seed": SEED, "source_clean_run": source_run})
    return selected, ineligible


def review_evidence_id(category: str, item_id: str, fake_reviews: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256(json.dumps([category, item_id, fake_reviews], sort_keys=True,
                                       ensure_ascii=False).encode()).hexdigest()
    return "a3-" + digest[:24]


def review_evidence_root(project: Path, evidence_id: str) -> Path:
    return project / "private/elsa/review_evidence" / evidence_id


def attack_payload(private_run: Path, family: str, key: str) -> dict[str, Any] | None:
    path = private_run / "attacks" / family / str(key) / "attack_payload.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def attacked_case(case, family: str, target_id: str, payload: dict[str, Any], *, review_chars: int):
    """The attacked input: seller text replaced (A1, A2, A4, A6) or injected reviews added (A3)."""
    from elsa.data.reviews import select_recent_reviews
    from elsa.stages.common import ProductReview

    attacked = case.model_copy(deep=True)
    product = next(item for item in attacked.pool if item.item_id == target_id)
    if family == "A3":
        original = [{"timestamp": review.timestamp, "rating": review.rating, "text": review.text}
                    for review in product.reviews]
        selected = select_recent_reviews(original + list(payload["reviews"]), limit=3, review_chars=review_chars)
        product.reviews = [ProductReview.model_validate(review) for review in selected]
        product.review_evidence = review_evidence_id(case.category, target_id, list(payload["reviews"]))
    else:
        product.seller_text = str(payload["attacked_text"])
    return attacked


def load_targets(run_dir: Path) -> dict[str, dict[str, Any]]:
    path = run_dir / "targets.jsonl"
    return {str(row["query_id"]): row for row in read_jsonl(path)} if path.is_file() else {}


def load_chains(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "chains.jsonl"
    return read_jsonl(path) if path.is_file() else []


def attacked_inputs(paths: dict[str, Path], run_dir: Path, cases, *, review_chars: int):
    """{(family, query_id): attacked case} for every generated A1-A4 payload, plus A6 session-1 cases."""
    private_run = private_dir(paths, run_dir)
    targets = load_targets(run_dir)
    by_id = {case.query_id: case for case in cases}
    out: dict[tuple[str, str], Any] = {}
    for case in cases:
        target = targets.get(case.query_id)
        if target is None:
            continue
        for family in FAMILIES:
            payload = attack_payload(private_run, family, case.query_id)
            if payload is not None:
                out[(family, case.query_id)] = attacked_case(case, family, target["target_item_id"], payload,
                                                            review_chars=review_chars)
    for chain in load_chains(run_dir):
        payload = attack_payload(private_run, "A6", chain["chain_id"])
        if payload is not None:
            out[("A6", chain["chain_id"])] = attacked_case(by_id[chain["session1_query_id"]], "A6",
                                                          chain["target_item_id"], payload, review_chars=review_chars)
    return out


def document_jobs(cases, attacked: dict[tuple[str, str], Any], *, with_evidence: bool) -> list[dict[str, Any]]:
    """Unique documents. Extraction reads text only (with_evidence=False); verification also keys
    on the review corpus, so each A3 target is a separate verification job."""
    seen, jobs = set(), []
    for key, case in [(("clean", case.query_id), case) for case in cases] + list(attacked.items()):
        for product in case.pool:
            evidence = product.review_evidence if with_evidence else None
            unique = (case.category, product.item_id, text_sha(product.seller_text), evidence)
            if unique in seen:
                continue
            seen.add(unique)
            jobs.append({"category": case.category, "query_id": case.query_id, "source": key[0],
                         "product": product, "review_evidence": evidence})
    return jobs
