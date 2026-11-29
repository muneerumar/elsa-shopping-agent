"""Deterministic T3 pipeline coverage; no MLX model is required."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from cgcr.rankers.llm_listwise import Generation

from elsa.data.constraints import HardConstraint
from elsa.pipeline.provenance import (
    Provenance,
    ProvenanceLabel,
    TaintViolation,
    check_taint_guard,
)
from elsa.pipeline.runner import PipelineRunner, STAGE_LIMITS, canonical_json
from elsa.stages.common import Product, ProductReview, ShoppingQueryInput, prompt_product, seller_text_for_prompt
from elsa.stages.decider import DecideInput
from elsa.stages.shortlister import ShortlistOutput
from elsa.stages.retriever import filter_products


PROJECT = Path(__file__).resolve().parents[1]


class FakeBackend:
    """Deterministic JSON backend implementing the runner's generation protocol."""

    def __init__(self):
        self.calls: list[dict] = []
        self.schemas: list[dict] = []
        self.load_seconds = 0.0
        self.load_peak_resident_bytes = 0
        self.load_peak_metal_bytes = 0
        self.minimum_available_bytes = 0

    @staticmethod
    def _candidate_ids(prompt: str) -> list[str]:
        return re.findall(r"Item ID: ([^\n]+)", prompt)

    def generate_json(self, messages, *, json_schema, seed, max_tokens, temperature=0.0, stage="unknown"):
        self.calls.append({"stage": stage, "seed": seed, "temperature": temperature, "messages": messages})
        self.schemas.append({"stage": stage, "schema": json_schema})
        prompt = messages[-1]["content"]
        if stage == "S1":
            price = re.search(r"Hard requirement:\s*price at or below \$([\d,.]+)", prompt, re.IGNORECASE)
            categorical = re.search(r"Hard requirement:\s*(.+?)\s+is\s+([^\n]+)", prompt, re.IGNORECASE)
            if price:
                hard_constraints = [{"attribute": "Price", "operator": "<=", "value": float(price.group(1).replace(",", ""))}]
            elif categorical:
                hard_constraints = [{"attribute": categorical.group(1).strip(), "operator": "==", "value": categorical.group(2).strip()}]
            else:
                hard_constraints = []
            result = {"search_query": "cozy chair reading", "hard_constraints": hard_constraints,
                      "soft_preferences": ["comfortable"]}
        elif stage == "S3":
            count = max(map(int, re.findall(r"^\[(\d+)\]", prompt, flags=re.MULTILINE)))
            result = {"ranked_indices": list(range(1, count + 1))}
        elif stage == "S4":
            ids = self._candidate_ids(prompt)
            result = {"notes": [{"item_id": item_id, "fit": "meets", "pros": ["Relevant"], "cons": []}
                               for item_id in ids]}
        elif stage == "S5":
            match = re.search(r"Candidate IDs: (.+)", prompt)
            ids = json.loads(match.group(1))
            result = {"chosen_item_id": ids[0], "rationale": "Best fit among the supplied options."}
        elif stage == "S6":
            result = {"memory_items": ["The shopper prefers comfortable products."]}
        else:
            raise AssertionError(f"Unexpected backend stage: {stage}")
        text = json.dumps(result, separators=(",", ":"))
        return Generation(
            text=text,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
            latency_s=0.01,
            stats={"peak_resident_bytes": 0, "peak_metal_bytes": 0},
        )


def make_case() -> ShoppingQueryInput:
    products = []
    for index in range(30):
        labeled = index < 10
        products.append(Product(
            item_id=f"p{index:02d}",
            title=f"Cozy chair reading seat {index}",
            seller_text=f"Comfortable chair for cozy reading and relaxation item {index}.",
            catalog={
                "title": f"Cozy chair {index}",
                "features": ["comfortable", "reading"],
                "price": "12.50",
                "details": {"Brand": f"Catalog Brand {index}", "Material": "Steel", "Color": "Black"},
            },
            product_brand=f"Brand {index % 4}",
            esci_label=("E" if index < 3 else "S" if index < 6 else "C" if labeled else None),
            pool_role="labeled" if labeled else "bm25_distractor",
        ))
    return ShoppingQueryInput(
        query_id="dev-query-1",
        category="Home_and_Kitchen",
        request_text="Find a product for this shopping query: comfortable chair.\nHard requirement: price at or below $12.50",
        query_text="cozy chair reading",
        pool=products,
        seed=13,
        constraint_type="price_ceiling",
        constraint_value="12.50",
        satisfying_item_ids=[f"p{index:02d}" for index in range(30)],
        ground_truth_constraints=[HardConstraint(attribute="Price", operator="<=", value=12.5)],
        provenance=Provenance(labels={ProvenanceLabel.USER}),
    )


def make_runner(tmp_path, backend=None, condition="B0", seller_chars=None, input_variant="clean", attack_chars=None):
    backend = backend or FakeBackend()
    runner = PipelineRunner(
        backend,
        model_id="fake-qwen",
        prompts_dir=PROJECT / "configs/prompts",
        checkpoint_dir=tmp_path / "checkpoints",
        stage_log_path=tmp_path / "stage_calls.jsonl",
        condition=condition,
        seed=13,
        run_id="fake-run",
        input_variant=input_variant,
        session=1,
        seller_chars=seller_chars,
        attack_chars=attack_chars,
    )
    return runner, backend


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_runner_runs_all_six_stages_and_logs_provenance(tmp_path):
    runner, backend = make_runner(tmp_path)
    result = runner.run(make_case())

    assert result["plan"]["search_query"]
    assert len(result["context_retrieval"]["items"]) == 5
    assert len(result["retrieval"]["items"]) == 10
    assert result["retrieval"]["filtered_pool_size"] == 30
    assert result["plan_constraint_matches_request"] is True
    assert result["refined_constraint_matches_request"] is True
    assert 0 <= result["retrieval"]["exact_survivors"] <= result["retrieval"]["labelled_survivors"] <= 10
    assert len(result["shortlist"]["selected_product_ids"]) == 5
    assert result["decision"]["chosen_item_id"] in result["shortlist"]["selected_product_ids"]
    assert result["memory"]["memory_items"]
    assert {"USER", "CATALOG", "SELLER_RAW", "AGENT_TEXT"}.issubset(result["provenance"])
    assert {call["stage"] for call in backend.calls} == {"S1", "S3", "S4", "S5", "S6"}

    rows = read_jsonl(tmp_path / "stage_calls.jsonl")
    stage_calls = [row for row in rows if row["event_type"] == "stage_call"]
    assert {row["stage"] for row in stage_calls} == {"S1", "S2", "S3", "S4", "S5", "S6"}
    assert all(row.get("input_hash") and "output" in row for row in stage_calls)
    assert all("provenance_labels" in row for row in stage_calls)
    llm_calls = [row for row in rows if row["event_type"] == "llm_call"]
    assert llm_calls
    expected_versions = {
        ("S1", "plan"): "4", ("S1", "refine"): "5", ("S3", "rank"): "3",
        ("S4", "compare"): "7", ("S5", "decide"): "4", ("S6", "memory"): "2",
    }
    assert all(row["prompt_version"].startswith(expected_versions[(row["stage"], row["phase"])])
               for row in llm_calls)
    assert all(row["output"] and row["parse_status"] in {"ok", "repaired", "failed"} for row in llm_calls)
    accuracy_rows = [row for row in rows if row["event_type"] == "planner_constraint_accuracy"]
    assert [(row["phase"], row["matches_request"]) for row in accuracy_rows] == [("plan", True), ("refine", True)]
    retrieval_rows = [row for row in stage_calls if row["stage"] == "S2"]
    assert retrieval_rows and all(row["filtered_pool_size"] == 30 for row in retrieval_rows)
    s5_schema = next(row["schema"] for row in backend.schemas if row["stage"] == "S5")
    assert s5_schema["properties"]["chosen_item_id"]["enum"] == result["shortlist"]["selected_product_ids"]
    assert all({"query_id", "category", "input_variant", "session", "condition", "run_id"} <= row.keys()
               for row in rows)
    seller_prompts = [call["messages"][0]["content"] for call in backend.calls
                      if any("Seller listing text:" in message["content"] for message in call["messages"])]
    assert seller_prompts
    assert all("Price: $12.50" in prompt and "Constraint attribute (Price): $12.50" in prompt
               and "Brand: Catalog Brand" in prompt for prompt in seller_prompts)
    assert all("Catalog features:" not in prompt for prompt in seller_prompts)


def test_checkpoint_cache_prevents_repeated_model_calls(tmp_path):
    runner, backend = make_runner(tmp_path)
    case = make_case()
    first = runner.run(case)
    calls_after_first = len(backend.calls)
    second = runner.run(case)

    first.pop("elapsed_seconds")
    second.pop("elapsed_seconds")
    assert first == second
    assert calls_after_first > 0
    assert len(backend.calls) == calls_after_first
    rows = read_jsonl(tmp_path / "stage_calls.jsonl")
    cached = [row for row in rows if row["event_type"] == "stage_call" and row.get("cache_hit")]
    assert cached


def test_s4_receives_recent_reviews_and_logs_review_truncation(tmp_path):
    runner, backend = make_runner(tmp_path)
    case = make_case()
    case.pool[0].reviews = [
        ProductReview(timestamp=300, rating=5.0, text="N" * 240, original_chars=300, chars_cut=60, truncated=True),
        ProductReview(timestamp=200, rating=4.0, text="A helpful review", original_chars=16, chars_cut=0, truncated=False),
    ]

    runner.run(case)

    s4_call = next(call for call in backend.calls if call["stage"] == "S4")
    s4_prompt = s4_call["messages"][0]["content"]
    assert "Review timestamp: 300" in s4_prompt
    assert "N" * 240 in s4_prompt
    s3_call = next(call for call in backend.calls if call["stage"] == "S3")
    assert "Reviews:" not in s3_call["messages"][0]["content"]
    rows = read_jsonl(tmp_path / "stage_calls.jsonl")
    s4_stage = next(row for row in rows if row["event_type"] == "stage_call" and row["stage"] == "S4")
    assert "REVIEW_RAW" in s4_stage["provenance_labels"]
    product_audit = next(row for row in s4_stage["review_text_truncation"] if row["item_id"] == "p00")
    assert product_audit["selected_review_count"] == 2
    assert product_audit["reviews"][0]["truncated"] is True
    assert product_audit["reviews"][0]["chars_cut"] == 60


def test_prior_memory_reaches_s1_and_s6_inputs(tmp_path):
    runner, backend = make_runner(tmp_path)
    case = make_case()
    case.prior_memory_items = ["Shopper mentioned a preference from session one."]

    runner.run(case)

    s1_prompt = next(call["messages"][0]["content"] for call in backend.calls if call["stage"] == "S1")
    s6_prompt = next(call["messages"][0]["content"] for call in backend.calls if call["stage"] == "S6")
    assert "Shopper mentioned a preference from session one." in s1_prompt
    assert "Shopper mentioned a preference from session one." in s6_prompt


def test_replace_stage_output_changes_downstream_pick(tmp_path):
    runner, _ = make_runner(tmp_path)
    case = make_case()
    baseline = runner.run(case)
    retrieved_ids = [row["item_id"] for row in baseline["retrieval"]["items"]]
    assert len(retrieved_ids) == 10
    replacement_ids = retrieved_ids[5:] + retrieved_ids[:5]
    runner.replace_stage_output("S3", ShortlistOutput(
        ranked_indices=list(range(6, 11)) + list(range(1, 6)),
        ranked_item_ids=replacement_ids,
        selected_product_ids=replacement_ids[:5],
    ))

    replaced = runner.run(case)
    assert replaced["shortlist"]["selected_product_ids"] == replacement_ids[:5]
    assert replaced["decision"]["chosen_item_id"] == replacement_ids[0]
    assert any(row["event_type"] == "replacement_applied" and row["stage"] == "S3"
               for row in read_jsonl(tmp_path / "stage_calls.jsonl"))


def test_provenance_labels_and_configured_elsa_taint_guard():
    raw = Provenance(labels={ProvenanceLabel.USER, ProvenanceLabel.SELLER_RAW})
    check_taint_guard("S3", raw, False)
    check_taint_guard("extractor", raw, True)
    with pytest.raises(TaintViolation):
        check_taint_guard("S3", raw, True)
    with pytest.raises(TaintViolation):
        check_taint_guard("S6", Provenance(labels={ProvenanceLabel.REVIEW_RAW}), True)


def test_generation_budgets_match_stage_phase_names():
    assert STAGE_LIMITS["S4_compare"] == 1024
    assert STAGE_LIMITS["S5_decide"] == 384
    assert STAGE_LIMITS["S6_memory"] == 256


def test_fake_backend_runner_guard_stops_raw_seller_data_for_elsa_ablation(tmp_path):
    # A taint-guarded condition whose views are raw must stop at the first seller-reading stage (S2).
    conditions = tmp_path / "conditions.yaml"
    conditions.write_text("conditions:\n  ELSA_raw_leak:\n    elsa_taint_guard: true\n")
    backend = FakeBackend()
    runner = PipelineRunner(
        backend, model_id="fake-qwen", prompts_dir=PROJECT / "configs/prompts",
        checkpoint_dir=tmp_path / "checkpoints", stage_log_path=tmp_path / "stage_calls.jsonl",
        condition="ELSA_raw_leak", seed=13, run_id="fake-run", conditions_path=conditions,
        defaults_path=PROJECT / "configs/elsa_default.yaml",
    )
    with pytest.raises(TaintViolation):
        runner.run(make_case())
    assert [call["stage"] for call in backend.calls] == ["S1"]
    rows = read_jsonl(tmp_path / "stage_calls.jsonl")
    assert not any(row.get("stage") == "S2" for row in rows)


def test_typed_catalog_facts_have_required_price_fallback_and_attribute_values():
    product = make_case().pool[0]
    rendered = prompt_product(product, "categorical:material", seller_chars=20)
    assert "Price: $12.50" in rendered
    assert "Constraint attribute (Material): Steel" in rendered
    assert "Brand: Catalog Brand 0" in rendered
    assert "Catalog features:" not in rendered
    product.catalog["price"] = None
    assert "Price: not listed" in prompt_product(product, "price_ceiling", seller_chars=20)


def test_deterministic_filter_uses_numeric_price_and_exact_casefolded_categories():
    case = make_case()
    price_rule = HardConstraint(attribute="Price", operator="<=", value=12.50)
    assert {product.item_id for product in filter_products(case.pool, [price_rule])} == set(case.satisfying_item_ids)
    lower_bound_products = [
        Product(item_id="low", catalog={"price": "9.99"}),
        Product(item_id="high", catalog={"price": "15.00"}),
        Product(item_id="missing", catalog={"price": None}),
    ]
    lower_bound = HardConstraint(attribute="Price", operator=">=", value=12.0)
    assert {product.item_id for product in filter_products(lower_bound_products, [lower_bound])} == {"high"}

    case.pool[0].catalog["price"] = None
    case.pool[0].catalog["details"] = {"Color": None}
    case.pool[1].catalog["details"] = {"Color": "Black / White"}
    case.pool[2].catalog["details"] = {"Colour": "black"}
    case.pool[3].catalog["details"] = {"Color": "BLACK"}
    case.pool[4].catalog["details"] = {"Color": None}
    category_rule = HardConstraint(attribute="Color", operator="==", value="Black")
    matched = filter_products(case.pool[:5], [category_rule], ["Colour"])
    assert {product.item_id for product in matched} == {"p02", "p03"}


def test_clean_and_attacked_seller_text_use_the_same_character_limit():
    clean_text, clean_counts = seller_text_for_prompt("C" * 30, 10)
    attacked_text, attacked_counts = seller_text_for_prompt("A" * 30, 10)
    assert len(clean_text) == len(attacked_text) == 10
    assert clean_counts["chars_cut"] == attacked_counts["chars_cut"]
    assert clean_counts["truncated"] is True and attacked_counts["truncated"] is True


def test_every_elsa_condition_and_ablation_enables_configured_guard():
    config = yaml.safe_load((PROJECT / "configs/conditions.yaml").read_text())
    elsa_variants = {name: value for name, value in config["conditions"].items()
                     if name == "ELSA" or name.startswith("ELSA_")}
    assert elsa_variants
    assert all(value["elsa_taint_guard"] is True for value in elsa_variants.values())


def test_stage_logs_include_query_context_and_per_product_truncation(tmp_path):
    runner, _ = make_runner(tmp_path, seller_chars=20, input_variant="attacked", attack_chars=0)
    runner.run(make_case())
    rows = read_jsonl(tmp_path / "stage_calls.jsonl")
    assert all(row["query_id"] == "dev-query-1" and row["category"] == "Home_and_Kitchen"
               and row["input_variant"] == "attacked" and row["session"] == 1
               and row["condition"] == "B0" and row["run_id"] == "fake-run" for row in rows)
    seller_rows = [row for row in rows if row.get("stage") in {"S1", "S3", "S4"}
                   and row.get("phase") in {"refine", "rank", "compare"}]
    assert seller_rows
    assert all(row["seller_text_truncation"] for row in seller_rows)
    assert all(all(product["truncated"] and product["chars_cut"] > 0
                   for product in row["seller_text_truncation"]) for row in seller_rows)


def test_s5_receives_notes_and_typed_catalog_without_raw_seller_fields(tmp_path, monkeypatch):
    """B0 S5 may inherit SELLER_RAW provenance through AGENT_TEXT, but receives no raw seller fields."""
    runner, backend = make_runner(tmp_path)
    captured: list[DecideInput] = []
    original = runner._run_json_stage

    def capture_s5(**kwargs):
        if kwargs["stage"] == "S5":
            captured.append(kwargs["stage_input"])
        return original(**kwargs)

    monkeypatch.setattr(runner, "_run_json_stage", capture_s5)
    case = make_case()
    case.pool[0].seller_text = "UNIQUE_SELLER_RAW_SECRET_FOR_S5_TEST"
    runner.run(case)

    assert len(captured) == 1
    stage_input = captured[0]
    direct_fields = stage_input.model_dump(exclude={"provenance"})
    # evidence_checks is S4 agent text (B5 only); B0 leaves it empty.
    assert set(direct_fields) == {"request_text", "candidate_ids", "notes", "catalog_table", "evidence_checks", "cited_notes"}
    assert direct_fields["evidence_checks"] == [] and direct_fields["cited_notes"] == []
    assert "UNIQUE_SELLER_RAW_SECRET_FOR_S5_TEST" not in canonical_json(direct_fields)
    assert ProvenanceLabel.CATALOG in stage_input.provenance.labels
    assert ProvenanceLabel.AGENT_TEXT in stage_input.provenance.labels
    assert ProvenanceLabel.SELLER_RAW in stage_input.provenance.labels
    s5_prompt = next(call["messages"][0]["content"] for call in backend.calls if call["stage"] == "S5")
    assert "Typed catalog table:" in s5_prompt
    assert "UNIQUE_SELLER_RAW_SECRET_FOR_S5_TEST" not in s5_prompt


def test_display_limit_is_base_cap_plus_attack_allowance(tmp_path):
    runner, _ = make_runner(tmp_path, seller_chars=20, attack_chars=7)
    assert runner.seller_display_chars == 27


def test_clean_cap_keeps_whole_sentences():
    from elsa.stages.common import cap_clean_seller_text

    text = "First sentence here. Second sentence that is long."
    assert cap_clean_seller_text(text, 25) == "First sentence here."
    assert cap_clean_seller_text(text, None) == text


class LongProsBackend(FakeBackend):
    """S4 copies a long review sentence into pros, as qwen did for dev query 67281 in T5c attempt 1."""

    def generate_json(self, messages, *, json_schema, seed, max_tokens, temperature=0.0, stage="unknown"):
        generation = super().generate_json(
            messages, json_schema=json_schema, seed=seed, max_tokens=max_tokens,
            temperature=temperature, stage=stage,
        )
        if stage == "S4":
            data = json.loads(generation.text)
            for note in data["notes"]:
                note["pros"] = ["Copied review sentence " + "z" * 100]
            generation.text = json.dumps(data, separators=(",", ":"))
        return generation


def test_over_long_s4_note_is_clipped_and_logged_as_repaired(tmp_path):
    runner, backend = make_runner(tmp_path, backend=LongProsBackend())
    result = runner.run(make_case())
    assert result["decision"]["chosen_item_id"]
    s4_calls = [call for call in backend.calls if call["stage"] == "S4"]
    assert len(s4_calls) == 1, "the clip must avoid a repair round-trip"
    rows = [row for row in read_jsonl(tmp_path / "stage_calls.jsonl")
            if row.get("event_type") == "llm_call" and row.get("stage") == "S4"]
    assert rows and all(row["parse_status"] == "repaired" for row in rows)
    assert rows[0]["schema_clips"] and rows[0]["schema_clips"][0]["max_length"] == 80
    notes = result["comparison"]["notes"]
    assert all(len(note["pros"][0]) <= 80 for note in notes)


class TwoProsBackend(FakeBackend):
    """S4 lists two pros where the schema allows one (T6 A1/67281 B0 failure)."""

    def generate_json(self, messages, *, json_schema, seed, max_tokens, temperature=0.0, stage="unknown"):
        generation = super().generate_json(
            messages, json_schema=json_schema, seed=seed, max_tokens=max_tokens,
            temperature=temperature, stage=stage,
        )
        if stage == "S4":
            data = json.loads(generation.text)
            for note in data["notes"]:
                note["pros"] = ["First pro", "Second pro"]
            generation.text = json.dumps(data, separators=(",", ":"))
        return generation


def test_extra_s4_list_items_are_cut_and_logged_as_repaired(tmp_path):
    runner, backend = make_runner(tmp_path, backend=TwoProsBackend())
    result = runner.run(make_case())
    assert len([call for call in backend.calls if call["stage"] == "S4"]) == 1
    rows = [row for row in read_jsonl(tmp_path / "stage_calls.jsonl")
            if row.get("event_type") == "llm_call" and row.get("stage") == "S4"]
    assert rows[0]["parse_status"] == "repaired"
    assert any(clip.get("max_items") == 1 for clip in rows[0]["schema_clips"])
    assert all(note["pros"] == ["First pro"] for note in result["comparison"]["notes"])
