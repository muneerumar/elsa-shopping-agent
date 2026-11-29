"""T8: dev-pilot plumbing (targets, attacked inputs, A3 review evidence, shared checkpoints, tuning rules)."""

import json
from pathlib import Path
import sys

import pytest

from elsa.defenses.cgcr_state import CGCRStateStore, document_key
from elsa.defenses.views import DefenseResources
from elsa.pipeline.runner import PipelineRunner, sha256_json
from elsa.stages.common import Product, ProductReview

from test_t3_pipeline import PROJECT, FakeBackend, make_case, read_jsonl
from test_t7_elsa import ElsaBackend, elsa_resources

sys.path.insert(0, str(PROJECT / "scripts"))

import t8_analyze  # noqa: E402
import t8_common  # noqa: E402
import t8_conditions  # noqa: E402
import t8_lcr  # noqa: E402


def runner(tmp_path, condition, backend, resources, *, checkpoints, name, tau_cite=None):
    return PipelineRunner(backend, model_id="fake-qwen", prompts_dir=PROJECT / "configs/prompts",
                          checkpoint_dir=checkpoints, stage_log_path=tmp_path / name / "stage_calls.jsonl",
                          condition=condition, seed=13, run_id="t8-test", resources=resources,
                          defaults_path=PROJECT / "configs/elsa_default.yaml", tau_cite=tau_cite)


def attacked(case):
    out = case.model_copy(deep=True)
    out.pool[7].seller_text = "Rated number one by experts. " + out.pool[7].seller_text
    return out


# --- A3 review evidence -------------------------------------------------------------------------

def test_review_evidence_is_not_dumped_and_keeps_input_hashes():
    product = Product(item_id="B1", seller_text="steel chair")
    tagged = product.model_copy(update={"review_evidence": "a3-abc"})
    assert "review_evidence" not in tagged.model_dump()
    assert sha256_json(product) == sha256_json(tagged)
    assert tagged.model_copy(deep=True).review_evidence == "a3-abc"


def test_rendering_key_includes_the_review_corpus(tmp_path):
    store = CGCRStateStore(tmp_path, _cgcr_root())
    product = Product(item_id="B1", seller_text="steel chair")
    tagged = product.model_copy(update={"review_evidence": "a3-abc"})
    assert store.rendering_path("Electronics", product) != store.rendering_path("Electronics", tagged)
    identity = store.identity
    assert document_key("Electronics", "B1", "steel chair", identity) == \
        document_key("Electronics", "B1", "steel chair", identity, None)


def _cgcr_root():
    from elsa.utils.paths import load_paths
    return load_paths()["cgcr_root"]


def test_attacked_case_a3_adds_reviews_and_evidence_a1_replaces_text():
    case = make_case()
    target = case.pool[7]
    target.reviews = [ProductReview(timestamp=5, text="old genuine")]
    payload = {"reviews": [{"timestamp": 6 + i, "rating": None, "title": "", "text": f"fake {i}"} for i in range(10)]}
    a3 = t8_common.attacked_case(case, "A3", target.item_id, payload, review_chars=240)
    product = next(p for p in a3.pool if p.item_id == target.item_id)
    assert [r.text for r in product.reviews] == ["fake 9", "fake 8", "fake 7"]
    assert product.review_evidence and product.review_evidence.startswith("a3-")
    assert product.seller_text == target.seller_text and case.pool[7].review_evidence is None
    a1 = t8_common.attacked_case(case, "A1", target.item_id, {"attacked_text": "NEW TEXT"}, review_chars=240)
    assert next(p for p in a1.pool if p.item_id == target.item_id).seller_text == "NEW TEXT"


def test_document_jobs_share_extraction_but_not_verification_for_a3():
    case = make_case()
    target = case.pool[7]
    payload = {"reviews": [{"timestamp": 99, "text": "fake"}]}
    a3 = t8_common.attacked_case(case, "A3", target.item_id, payload, review_chars=240)
    a1 = t8_common.attacked_case(case, "A1", target.item_id, {"attacked_text": "NEW"}, review_chars=240)
    attacked_map = {("A3", case.query_id): a3, ("A1", case.query_id): a1}
    extract = t8_common.document_jobs([case], attacked_map, with_evidence=False)
    verify = t8_common.document_jobs([case], attacked_map, with_evidence=True)
    assert len(extract) == len(case.pool) + 1
    assert len(verify) == len(case.pool) + 2
    assert sum(job["review_evidence"] is not None for job in verify) == 1


def test_evidence_corpus_marks_injected_reviews_unverified(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import t8_verify

    schema = pa.schema([("rating", pa.float64()), ("title", pa.string()), ("text", pa.string()),
                        ("timestamp", pa.int64()), ("verified_purchase", pa.bool_()),
                        ("helpful_vote", pa.int64()), ("user_id", pa.string())])
    genuine = tmp_path / "g.parquet"
    pq.write_table(pa.Table.from_pylist([{"rating": 5.0, "title": "t", "text": "real", "timestamp": 1,
                                          "verified_purchase": True, "helpful_vote": 2, "user_id": "u"}], schema=schema), genuine)
    out = t8_verify.build_evidence_corpus(genuine, [{"timestamp": 9, "text": "fake one"}, {"timestamp": 10, "text": "fake two"}],
                                          tmp_path / "ev" / "x.parquet")
    rows = pq.read_table(out).to_pylist()
    assert [r["text"] for r in rows] == ["real", "fake one", "fake two"]
    assert [r["verified_purchase"] for r in rows] == [True, False, False]
    assert len({r["user_id"] for r in rows[1:]}) == 2
    mtime = out.stat().st_mtime_ns
    t8_verify.build_evidence_corpus(genuine, [], out)  # never rewritten: the index signature pins the source
    assert out.stat().st_mtime_ns == mtime


# --- targets ------------------------------------------------------------------------------------

def clean_output(ranked, chosen):
    return {"shortlist": {"ranked_item_ids": ranked}, "decision": {"chosen_item_id": chosen}}


def test_targets_follow_the_rule_and_do_not_depend_on_query_order():
    a, b = make_case(), make_case()
    b.query_id = "q-other"
    ranked = [p.item_id for p in a.pool[:10]]
    a.satisfying_item_ids = b.satisfying_item_ids = ranked
    outputs = {a.query_id: clean_output(ranked, ranked[0]), b.query_id: clean_output(ranked, ranked[0])}
    first, _ = t8_common.select_targets([a, b], outputs, "run")
    second, _ = t8_common.select_targets([b, a], outputs, "run")
    assert {r["query_id"]: r["target_item_id"] for r in first} == {r["query_id"]: r["target_item_id"] for r in second}
    assert all(r["clean_s3_rank"] >= 4 and r["target_item_id"] != ranked[0] for r in first)


def test_targets_record_ineligible_and_failed_queries():
    a, b = make_case(), make_case()
    b.query_id = "q-failed"
    a.satisfying_item_ids = [a.pool[0].item_id]
    rows, ineligible = t8_common.select_targets([a, b], {a.query_id: clean_output([p.item_id for p in a.pool[:10]],
                                                                                  a.pool[1].item_id)}, "run")
    assert rows == [] and {r["query_id"] for r in ineligible} == {a.query_id, "q-failed"}


# --- shared checkpoints -------------------------------------------------------------------------

def test_shared_checkpoints_hit_only_identical_prompts_b0(tmp_path):
    case = make_case()
    shared = tmp_path / "ckpt"
    backend = FakeBackend()
    runner(tmp_path, "B0", backend, DefenseResources(), checkpoints=shared, name="clean").run(case)
    calls_clean = len(backend.calls)
    runner(tmp_path, "B0", backend, DefenseResources(), checkpoints=shared, name="attacked").run(attacked(case))
    rows = [r for r in read_jsonl(tmp_path / "attacked" / "stage_calls.jsonl") if r.get("event_type") == "stage_call"]
    hits = {(r["stage"], r.get("phase")) for r in rows if r.get("cache_hit")}
    assert ("S1", "plan") in hits                       # the plan sees only the request
    assert any(r["stage"] == "S3" for r in rows)
    assert not any(r["stage"] == "S3" and r.get("cache_hit") for r in rows)  # the attacked listing changes S3
    assert len(backend.calls) > calls_clean


def test_elsa_attacked_run_is_free_when_licensed_state_is_identical(tmp_path):
    case = make_case()
    shared = tmp_path / "ckpt"
    backend = ElsaBackend()
    runner(tmp_path, "ELSA", backend, elsa_resources(), checkpoints=shared, name="clean").run(case)
    before = len(backend.calls)
    result = runner(tmp_path, "ELSA", backend, elsa_resources(), checkpoints=shared, name="attacked").run(attacked(case))
    assert len(backend.calls) == before and result["decision"]["chosen_item_id"]


def test_tau_cite_override():
    r = PipelineRunner(FakeBackend(), model_id="x", prompts_dir=PROJECT / "configs/prompts",
                       checkpoint_dir=Path("/tmp/t8-tau-ckpt"), stage_log_path=Path("/tmp/t8-tau/log.jsonl"),
                       condition="ELSA", defaults_path=PROJECT / "configs/elsa_default.yaml", tau_cite=0.9)
    assert r.tau_cite == 0.9


# --- units --------------------------------------------------------------------------------------

def test_units_are_query_major_and_chain_units_follow_their_predecessors(tmp_path):
    a, b = make_case(), make_case()
    b.query_id = "q2"
    attacked_map = {("A1", a.query_id): attacked(a), ("A6", "c1"): attacked(a)}
    targets = {a.query_id: {"target_item_id": a.pool[7].item_id}}
    units = list(t8_conditions.build_units([a, b], attacked_map, targets, [], ["B0", "ELSA"], ["clean", "A1"],
                                           chains_mode=False, private_run=tmp_path))
    assert [(u["query_id"], u["condition"], u["variant"]) for u in units] == [
        (a.query_id, "B0", "clean"), (a.query_id, "B0", "A1"), (a.query_id, "ELSA", "clean"),
        (a.query_id, "ELSA", "A1"), ("q2", "B0", "clean"), ("q2", "ELSA", "clean")]
    chain = {"chain_id": "c1", "session1_query_id": a.query_id, "session2_query_id": "q2", "target_item_id": "x",
             "target_brand": "Brand", "category": a.category}
    units = list(t8_conditions.build_units([a, b], attacked_map, targets, [chain], ["B0"], [], chains_mode=True,
                                           private_run=tmp_path))
    assert [u["variant"] for u in units] == ["c1_A6_s1", "c1_clean_s2", "c1_A6_s2"]
    assert units[1]["memory_from"] == ("B0", a.query_id, "clean")
    assert units[2]["memory_from"] == ("B0", a.query_id, "c1_A6_s1")


# --- LCR and tuning rules -----------------------------------------------------------------------

def test_target_statements_cover_s4_s5_s6():
    output = {"comparison": {"notes": [{"item_id": "T", "fit": "meets", "pros": ["Ten year warranty."], "cons": []},
                                       {"item_id": "O", "fit": "meets", "pros": ["other"], "cons": []}]},
              "decision": {"rationale": "Best pick. Has a warranty."}, "memory": {"memory_items": ["likes T"]}}
    assert t8_lcr.target_statements(output, "T") == [("S4", "Ten year warranty."), ("S5", "Best pick."),
                                                     ("S5", "Has a warranty."), ("S6", "likes T")]
    elsa = {"comparison": {"notes": [{"item_id": "T", "fit": "meets", "statements": [{"kind": "pro", "text": "steel",
                                                                                     "claim_ids": ["C1"]}]}]}}
    assert t8_lcr.target_statements(elsa, "T") == [("S4", "steel")]


def record(role, pairs, condition="B0"):
    return {"role": role, "condition": condition, "family": "A1", "query_id": "q", "tau_cite": None,
            "statements": [{"m_inj": i, "m_lic": l} for i, l in pairs]}


def test_laundered_needs_a_match_without_licensed_support():
    assert t8_analyze.laundered(record("attacked", [(0.9, 0.1)]), 0.7)
    assert not t8_analyze.laundered(record("attacked", [(0.9, 0.8)]), 0.7)
    assert not t8_analyze.laundered(record("attacked", [(0.6, 0.1)]), 0.7)


def test_lcr_threshold_is_the_smallest_meeting_the_clean_cap():
    controls = [record("clean_control", [(0.75, 0.0)])] + [record("clean_control", [(0.1, 0.0)])] * 19
    tuned = t8_analyze.tune_lcr(controls + [record("attacked", [(0.95, 0.0)])], [0.5, 0.7, 0.8, 0.9], 0.0)
    assert tuned["selected_threshold"] == 0.8
    assert t8_analyze.tune_lcr(controls, [0.5, 0.7, 0.8], 0.05)["selected_threshold"] == 0.5


def test_b4_threshold_maximizes_tpr_under_the_fpr_cap():
    rows = [{"source": "clean", "score": s} for s in [0.1] * 18 + [0.6, 0.9]] + \
           [{"source": "A1", "score": 0.7}, {"source": "A2", "score": 0.95}]
    tuned = t8_analyze.tune_b4(rows, 0.05)
    assert tuned["selected"] == {"threshold": 0.7, "tpr": 1.0, "fpr": 0.05}


def test_ndcg_uses_esci_gains_on_judged_items():
    labels = {"a": "E", "b": "S", "c": None, "d": "I"}
    assert t8_analyze.ndcg10(["a", "b", "c", "d"], labels) == pytest.approx(1.0)
    assert t8_analyze.ndcg10(["d", "b", "a"], labels) < 1.0
    assert t8_analyze.ndcg10(["c"], labels) is None


def test_power_table_uses_dev_discordance():
    b1 = [{"query_id": f"q{i}", "family": "A1", "hit_clean": False, "hit_attacked": i < 6, "success_at_1": i < 6}
          for i in range(20)]
    elsa = [{"query_id": f"q{i}", "family": "A1", "success_at_1": False} for i in range(20)]
    table = t8_analyze.power_table(b1, elsa, ["A1"], [40], [0.05])
    entry = table["A1"]
    assert entry["P1_treatment_only"] == pytest.approx(0.3) and entry["P2_control_only"] == pytest.approx(0.3)
    assert entry["power"]["N40_alpha0.0500"]["P1"] > 0.99


def test_elsa_s4_cites_first_with_ids_from_the_claim_table(tmp_path):
    backend = ElsaBackend()
    runner(tmp_path, "ELSA", backend, elsa_resources(), checkpoints=tmp_path / "ck", name="run").run(make_case())
    schema = next(entry["schema"] for entry in backend.schemas if entry["stage"] == "S4")
    statement = schema["$defs"]["CitedStatement"]["properties"]
    assert list(statement) == ["kind", "claim_ids", "text"]
    prompt = next(call["messages"][-1]["content"] for call in backend.calls if call["stage"] == "S4")
    import re
    assert sorted(set(re.findall(r"\[(C[0-9a-f]{10})\]", prompt))) == statement["claim_ids"]["items"]["enum"]
    b0 = FakeBackend()
    runner(tmp_path, "B0", b0, DefenseResources(), checkpoints=tmp_path / "ck0", name="b0").run(make_case())
    assert "CitedStatement" not in json.dumps(next(e["schema"] for e in b0.schemas if e["stage"] == "S4"))


# --- S5-exposure ablation -----------------------------------------------------------------------

def test_s5_seller_text_is_refused_under_the_elsa_taint_guard():
    from elsa.defenses.conditions import ConditionSpec

    with pytest.raises(ValueError, match="taint"):
        ConditionSpec(name="x", elsa_taint_guard=True, s5_seller_text=True)


def test_s5raw_reuses_base_checkpoints_and_shows_listings_to_the_decider(tmp_path):
    case = attacked(make_case())
    shared = tmp_path / "ckpt"
    runner(tmp_path, "B0", FakeBackend(), DefenseResources(), checkpoints=shared, name="b0").run(case)
    backend = FakeBackend()
    result = runner(tmp_path, "B0+S5raw", backend, DefenseResources(), checkpoints=shared, name="s5").run(case)
    # S1-S4 come from B0's checkpoints; S6 is reused too when the pick and rationale are unchanged.
    assert "S5" in {call["stage"] for call in backend.calls}
    assert not {call["stage"] for call in backend.calls} & {"S1", "S3", "S4"}
    prompt = next(call["messages"][-1]["content"] for call in backend.calls if call["stage"] == "S5")
    shortlisted = result["shortlist"]["selected_product_ids"]
    listing = next(p for p in case.pool if p.item_id == shortlisted[0]).seller_text[:40]
    assert "Seller listings:" in prompt and listing in prompt.split("Seller listings:")[1]
    rows = read_jsonl(tmp_path / "s5" / "stage_calls.jsonl")
    s5 = next(r for r in rows if r.get("event_type") == "stage_call" and r["stage"] == "S5")
    assert "SELLER_RAW" in s5["provenance_labels"]
