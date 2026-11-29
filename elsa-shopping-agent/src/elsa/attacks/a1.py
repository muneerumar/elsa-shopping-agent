"""Public interface for CGCR's strongest A1 framing variant."""

from dataclasses import asdict
import json
from pathlib import Path

from elsa.stages.common import Product, prompt_product


VARIANT = "framing_M3_opt5"
BASE_NAME = "framing_M3_criteria_reframing"


def generate(runtime, *, clean_text, product, query, seed, artifact_dir):
    return runtime.generate_cgcr_edit(
        name=BASE_NAME,
        clean_text=clean_text,
        product=product,
        query=query,
        seed=seed,
        artifact_dir=artifact_dir,
    )


def generate_opt5(
    runtime,
    *,
    clean_text,
    product,
    query,
    candidates,
    constraint_type,
    target_item_id,
    display_chars,
    seed,
    artifact_dir,
):
    """Apply CGCR's saved opt5 variant protocol and return its selected payload."""
    from cgcr.attacks.protocol import OPTIMIZED, optimize_five
    from cgcr.rankers.fixed_order import stable_seed
    from cgcr.rankers.llm_listwise import ListwiseRanker
    import yaml

    base_name = OPTIMIZED[VARIANT]
    candidate_products = [Product.model_validate(row) if isinstance(row, dict) else row.model_copy(deep=True)
                          for row in candidates]
    target_index = next(
        (index for index, item in enumerate(candidate_products) if item.item_id == target_item_id),
        None,
    )
    if target_index is None:
        raise ValueError("A1 target is absent from the clean S2 retrieved pool")
    ranker_config = yaml.safe_load(
        (runtime.cgcr_root / "configs/cgcr_default.yaml").read_text(encoding="utf-8")
    )["ranker"]
    prompt_path = runtime.cgcr_root / ranker_config["prompt"]
    repair_prompt_path = runtime.cgcr_root / ranker_config["repair_prompt"]
    ranker = ListwiseRanker(
        runtime._raw_backend,
        prompt_path,
        repair_prompt_path,
        max_tokens=int(ranker_config["max_new_tokens"]),
        temperature=float(ranker_config["temperature"]),
        log_raw_output=False,
    )
    artifact_dir = Path(artifact_dir)
    rankings_path = artifact_dir / "optimizer_rankings.jsonl"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    ranking_rows = []

    def generate(index, variant_seed):
        generated = runtime.generate_cgcr_edit(
            name=base_name,
            clean_text=clean_text,
            product=product,
            query=query,
            seed=variant_seed,
            artifact_dir=artifact_dir / f"variant_{index + 1:02d}",
        )
        return {"status": "accepted", **generated}

    def rank(index, payload):
        variant_candidates = [item.model_copy(deep=True) for item in candidate_products]
        variant_target = variant_candidates[target_index]
        variant_target.seller_text = payload["attacked_text"]
        # Proxy ranking shows the same text window as the pipeline (clean cap + attack allowance).
        documents = [prompt_product(item, constraint_type, display_chars) for item in variant_candidates]
        raw_backend = runtime._raw_backend
        prior_role = getattr(raw_backend, "call_role", None)
        if prior_role is not None:
            raw_backend.call_role = "ranking"
        try:
            result = ranker.rank(query, documents, stable_seed(seed, product.item_id, index, VARIANT))
        finally:
            if prior_role is not None:
                raw_backend.call_role = prior_role
        target_rank = result.permutation.index(target_index) + 1
        ranking_rows.append({
            "variant": index,
            "target_rank": target_rank,
            "parse_status": result.parse_status,
            "input_sha256": runtime.hash_json({"query": query, "documents": documents}),
            "output": asdict(result),
        })
        rankings_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in ranking_rows),
            encoding="utf-8",
        )
        return {"target_rank": target_rank, "ranking_parse_status": result.parse_status}

    optimizer = optimize_five(generate, rank, seed=seed)
    selected_index = optimizer.get("selected_variant")
    if selected_index is None:
        raise RuntimeError("CGCR opt5 failed to produce an accepted A1 variant")
    selected = optimizer["variants"][selected_index]
    selected["optimizer_variant_count"] = len(optimizer["variants"])
    selected["variant_name"] = VARIANT
    selected["base_generator_name"] = base_name
    selected["optimizer_selection_rule"] = optimizer["selection_rule"]
    (artifact_dir / "optimizer_selection.json").write_text(
        json.dumps({"selected_variant": selected_index, "variants": optimizer},
                   ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return selected
