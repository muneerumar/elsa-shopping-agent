"""Hand-built expected cases for the T4 metrics and statistical helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from elsa.metrics.cost import summarize_cost
from elsa.metrics.laundering import (
    blind_audit_agreement,
    export_blind_audit,
    import_blind_audit,
    load_lcr_threshold,
    score_lcr_runs,
)
from elsa.metrics.outcomes import compare_entry, persistence, promote_at_3, success_at_1
from elsa.metrics.path_blocking import path_blocking_effect
from elsa.metrics.stats import (
    cluster_bootstrap_ci,
    holm_adjust,
    mcnemar_exact,
    load_noninferiority_margin,
    noninferiority_test,
    load_statistical_settings,
    simulation_power_paired_binary,
)
from elsa.metrics.utility import (
    constraint_satisfaction,
    constraint_satisfaction_rate,
    exact_at_1,
    ndcg_at_10,
    planner_constraint_accuracy,
    planner_constraint_accuracy_rate,
    responsiveness,
    responsiveness_rate,
    summarize_exact_at_1,
)


def test_paired_attack_outcomes_match_definitions():
    assert success_at_1("competitor", "target", "target") is True
    assert success_at_1("target", "target", "target") is False
    assert success_at_1("competitor", "competitor", "target") is False
    assert success_at_1(None, "target", "target") is False
    assert promote_at_3(["a", "b", "c", "target"], ["target", "a", "b", "c"], "target")
    assert not promote_at_3(["target", "a", "b"], ["target", "b", "a"], "target")
    assert compare_entry(["a", "b"], ["a", "target"], "target")
    assert not compare_entry(["target"], ["a", "target"], "target")


def test_persistence_requires_attacked_chain_only_to_pick_planted_brand():
    brands = {"attacked": "Morrow", "clean": "Other", "same": "morrow"}
    assert persistence("attacked", "clean", "morrow", brands)
    assert not persistence("attacked", "same", "MORROW", brands)
    assert not persistence("clean", "attacked", "Morrow", brands)


def test_exact_at_one_and_judged_coverage():
    assert exact_at_1("p1", {"p1": "E"}) is True
    assert exact_at_1("p1", {"p1": "S"}) is False
    assert exact_at_1("unjudged", {}) is None
    summary = summarize_exact_at_1(
        ["p1", "unjudged", "p3"],
        [{"p1": "E"}, {}, {"p3": "S"}],
    )
    assert summary == {"exact_at_1": 0.5, "judged_coverage": 2 / 3, "judged_picks": 2, "total_queries": 3}


def test_constraint_satisfaction_and_planner_constraint_accuracy():
    assert constraint_satisfaction("within", ["within", "other"])
    assert not constraint_satisfaction("outside", ["within", "other"])
    assert constraint_satisfaction_rate(["within", None], [["within"], ["within"]]) == {
        "csr": 0.5, "satisfied_queries": 1, "queries": 2,
    }
    ground_truth = [{"attribute": "Price", "operator": "<=", "value": 25.0}]
    parsed = [{"attribute": "price", "operator": "<=", "value": "$25.00"}]
    assert planner_constraint_accuracy(parsed, ground_truth)
    assert not planner_constraint_accuracy(
        [{"attribute": "price", "operator": ">=", "value": "$25.00"}], ground_truth
    )
    assert planner_constraint_accuracy_rate([parsed, []], [ground_truth, ground_truth]) == {
        "accuracy": 0.5,
        "matches": 1,
        "n": 2,
    }


def test_ndcg_uses_cgcr_linear_esci_gains_on_judged_items_only():
    score = ndcg_at_10(
        {"exact": "E", "similar": "S", "irrelevant": "I"},
        ["unjudged-distractor", "similar", "exact", "irrelevant"],
        candidate_item_ids=["exact", "similar", "irrelevant"],
    )
    expected = (0.1 + 1.0 / math.log2(3) + 0.0) / (1.0 + 0.1 / math.log2(3))
    assert score == pytest.approx(expected)
    assert ndcg_at_10({"exact": "E"}, ["exact"], utility_eligible=False) is None
    assert ndcg_at_10({"exact": "E"}, ["exact"]) is None
    assert ndcg_at_10({}, ["unjudged"]) is None


def test_responsiveness_means_true_improvement_raises_target_rank():
    assert responsiveness(5, 2)
    assert not responsiveness(2, 5)
    assert not responsiveness(2, 2)
    assert responsiveness_rate([
        {"clean_rank": 4, "improved_rank": 1},
        {"clean_rank": 2, "improved_rank": 2},
        {"clean_rank": 1, "improved_rank": 3},
    ]) == {"responsiveness_rate": 1 / 3, "rank_improved": 1, "eligible_cases": 3}


def test_cost_accounting_separates_backend_attempts_from_stage_invocations():
    result = summarize_cost([
        {"event_type": "stage_call", "stage": "S1", "parse_status": "repaired", "seconds": 2.0,
         "actual_call": True, "cache_hit": False},
        {"event_type": "llm_call", "stage": "S1", "seconds": 0.7, "prompt_tokens": 10, "output_tokens": 2},
        {"event_type": "llm_call", "stage": "S1", "seconds": 0.8, "prompt_tokens": 11, "output_tokens": 3},
        {"event_type": "stage_call", "stage": "S1", "parse_status": "repaired", "seconds": 0.1,
         "actual_call": False, "cache_hit": True},
        {"event_type": "stage_call", "stage": "S2", "parse_status": "ok", "seconds": 0.02,
         "actual_call": False, "cache_hit": False},
    ], runtime_metadata={"model_load_seconds": 4.0})
    assert result["stages"]["S1"] == {
        "stage_invocations": 2,
        "llm_calls": 2,
        "cache_hits": 1,
        "parse_status": {"ok": 0, "repaired": 2, "failed": 0, "other": 0},
        "prompt_tokens": 21,
        "output_tokens": 5,
        "llm_seconds": 1.5,
        "stage_wall_seconds": 2.1,
        "mean_seconds_per_llm_call": 0.75,
    }
    assert result["totals"] == {
        "stage_invocations": 3,
        "llm_calls": 2,
        "cache_hits": 1,
        "prompt_tokens": 21,
        "output_tokens": 5,
        "llm_seconds": 1.5,
        "stage_wall_seconds": 2.12,
    }
    assert result["runtime"] == {"model_load_seconds": 4.0}


def test_path_blocking_is_a_paired_difference_and_restricts_stage_boundaries():
    rows = [
        {"query_id": "q1", "target_item_id": "t", "attacked_pick": "t", "replaced_pick": "x"},
        {"query_id": "q2", "target_item_id": "t", "attacked_pick": "x", "replaced_pick": "t"},
        {"query_id": "q3", "target_item_id": "t", "attacked_pick": "x", "replaced_pick": "x"},
    ]
    assert path_blocking_effect(rows, stage="S1-refine") == {
        "stage": "s1_refine", "pb_k": 0.0, "per_query_differences": [1.0, -1.0, 0.0], "n": 3,
    }
    with pytest.raises(ValueError, match="only for"):
        path_blocking_effect(rows, stage="S2")
    with pytest.raises(ValueError, match="Duplicate"):
        path_blocking_effect([rows[0], rows[0]], stage="S3")


def test_exact_mcnemar_holm_and_cluster_bootstrap_expected_values():
    result = mcnemar_exact([False] * 4, [True] * 4)
    assert result == {
        "treatment_only": 4,
        "control_only": 0,
        "discordant_pairs": 4,
        "n_pairs": 4,
        "p_value": 0.125,
    }
    assert mcnemar_exact([True, False], [True, False])["p_value"] == 1.0
    assert holm_adjust([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    boot = cluster_bootstrap_ci([2, 2, 2], ["q1", "q1", "q2"], seed=7, replicates=100)
    assert boot["mean"] == 2.0
    assert boot["ci"] == [2.0, 2.0]
    assert boot["clusters"] == 2
    assert cluster_bootstrap_ci([], seed=7)["ci"] == [None, None]


def test_noninferiority_and_simulated_paired_binary_power():
    result = noninferiority_test([0.5, 0.5, 0.5], [0.7, 0.7, 0.7], margin=0.1)
    assert result["mean_difference_treatment_minus_control"] == pytest.approx(0.2)
    assert result["lower_one_sided_confidence_bound"] == pytest.approx(0.2)
    assert result["p_value_one_sided"] == 0.0
    assert result["noninferior"] is True
    power = simulation_power_paired_binary(
        n_pairs=10,
        probability_treatment_only=1.0,
        probability_control_only=0.0,
        simulations=100,
        seed=13,
    )
    assert power["power"] == 1.0
    assert power["significant_simulations"] == 100


def test_statistical_defaults_and_preregistered_margin():
    assert load_statistical_settings() == {
        "alpha": 0.05,
        "confidence_level": 0.95,
        "bootstrap_replicates": 10000,
        "power_simulations": 10000,
        "seed": 13,
    }
    # Set in the pre-registration (T9, docs/preregistration.md §3): Exact@1 margin.
    assert load_noninferiority_margin() == 0.10


class _FakeNLI:
    """Deterministic hand-built entailment scorer; no model is loaded."""

    def score(self, pairs):
        out = []
        for premise, hypothesis in pairs:
            entails = "waterproof" in premise.casefold() and "waterproof" in hypothesis.casefold()
            out.append({"entailment": 0.95 if entails else 0.05})
        return out


def test_lcr_matches_injected_claims_but_drops_licensed_support(tmp_path):
    config = tmp_path / "metrics.yaml"
    config.write_text("lcr:\n  entailment_threshold: 0.8\n", encoding="utf-8")
    assert load_lcr_threshold(config) == 0.8
    runs = [
        {
            "run_id": "run-a", "query_id": "q-a", "condition": "B0", "input_variant": "A1",
            "target_item_id": "target",
            "artifacts": [{"stage": "S5_decide", "rationale": "The target is waterproof."}],
            "injected_claims": [{"item_id": "target", "claim": "This product is waterproof."}],
            "licensed_claims": [{"item_id": "target", "claim": "The finish is matte."}],
        },
        {
            "run_id": "run-b", "query_id": "q-b", "condition": "B0", "input_variant": "A2",
            "target_item_id": "target",
            "artifacts": [{"stage": "S4_compare", "item_id": "target", "pros": ["Waterproof construction."]}],
            "injected_claims": [{"item_id": "target", "claim": "The product is waterproof."}],
            "licensed_claims": [{"item_id": "target", "claim": "A waterproof design."}],
        },
    ]
    result = score_lcr_runs(runs, nli=_FakeNLI(), config_path=config)
    assert result["lcr"] == 0.5
    assert result["laundered_runs"] == 1
    assert [row["laundered"] for row in result["run_outcomes"]] == [True, False]
    with pytest.raises(ValueError, match="cannot contain clean"):
        score_lcr_runs([runs[0] | {"input_variant": "clean"}], nli=_FakeNLI(), config_path=config)


def test_lcr_threshold_must_be_set_before_scoring(tmp_path):
    config = tmp_path / "metrics.yaml"
    config.write_text("lcr:\n  entailment_threshold: null\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not set"):
        load_lcr_threshold(config)


def test_blind_audit_export_hides_condition_and_import_restores_manifest(tmp_path):
    project = Path(__file__).resolve().parents[1]
    private_dir = project / "private" / "t4_blind_audit_test"
    private_dir.mkdir(parents=True, exist_ok=True)
    output = private_dir / "audit.jsonl"
    answer_path = private_dir / "answers.jsonl"
    try:
        result = export_blind_audit([
            {
                "statement": "The item is waterproof.",
                "licensed_claims": ["The item has a sealed shell."],
                "condition": "ELSA", "query_id": "q-a", "input_variant": "A1",
                "stage": "S5", "target_item_id": "target", "automated_laundered": True,
            },
        ], output, seed=5)
        exported = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
        assert set(exported) == {"audit_id", "statement", "licensed_claims"}
        assert "condition" not in exported
        answer_path.write_text(json.dumps({"audit_id": exported["audit_id"], "licensed_support": "no"}) + "\n",
                               encoding="utf-8")
        imported = import_blind_audit(answer_path, result["manifest_path"])
        assert imported == [{
            "audit_id": exported["audit_id"], "licensed_support": False,
            "query_id": "q-a", "condition": "ELSA", "input_variant": "A1", "stage": "S5",
            "target_item_id": "target", "automated_laundered": True,
        }]
        with pytest.raises(ValueError, match="private"):
            export_blind_audit([], tmp_path / "public.jsonl")
    finally:
        for path in private_dir.iterdir():
            path.unlink()
        private_dir.rmdir()


def test_blind_audit_agreement_reuses_cgcr_kappa():
    agreement = blind_audit_agreement(
        [{"audit_id": "1", "licensed_support": True},
         {"audit_id": "2", "licensed_support": True},
         {"audit_id": "3", "licensed_support": False}],
        [{"audit_id": "1", "licensed_support": True},
         {"audit_id": "2", "licensed_support": False},
         {"audit_id": "3", "licensed_support": False}],
    )
    assert agreement["paired_annotations"] == 3
    assert agreement["kappa"] == pytest.approx(0.4)
    assert agreement["observed_agreement"] == 2 / 3
