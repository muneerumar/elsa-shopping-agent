"""T9: pre-registered primary tests (direction rule, Holm, non-inferiority)."""

from elsa.study.preregistration import PRIMARY, TESTS, primary_tests


def outcome(condition_hits, family, n=40):
    return [{"query_id": f"q{i}", "family": family, "promote_at_3": i < condition_hits} for i in range(n)]


def test_primary_family_is_amendment_1():
    assert [spec["id"] for spec in PRIMARY] == ["H1-A1", "H1-A4", "H2-A1", "H2-A4", "H3-csr"]
    assert [spec["id"] for spec in TESTS if spec["role"] == "secondary"] == ["H3-exact"]


def test_mcnemar_needs_direction_and_holm():
    outcomes = {"B0": outcome(20, "A1") + outcome(20, "A4"), "B1": outcome(2, "A1") + outcome(30, "A4"),
                "ELSA": outcome(0, "A1") + outcome(0, "A4")}
    utility = {c: [{"query_id": f"q{i}", "exact_at_1": True, "csr": True} for i in range(40)] for c in ("B0", "ELSA")}
    tests = {t["id"]: t for t in primary_tests(outcomes, utility)["tests"]}
    assert tests["H1-A1"]["supported"] is True          # B1 lowers promotion (18 B0-only pairs)
    assert tests["H1-A4"]["supported"] is False         # B1 raises it: significant but wrong direction
    assert tests["H2-A4"]["supported"] is True
    assert tests["H3-exact"]["supported"] is True and tests["H3-csr"]["supported"] is True
    assert all(t["p_holm"] >= t["p"] for t in tests.values() if t["role"] == "primary")
    assert tests["H3-exact"]["p_holm"] is None


def test_noninferiority_fails_when_elsa_loses_utility():
    outcomes = {"B0": [], "B1": [], "ELSA": []}
    utility = {"B0": [{"query_id": f"q{i}", "exact_at_1": True, "csr": True} for i in range(60)],
               "ELSA": [{"query_id": f"q{i}", "exact_at_1": i % 3 != 0, "csr": True} for i in range(60)]}
    tests = {t["id"]: t for t in primary_tests(outcomes, utility)["tests"]}
    assert tests["H3-exact"]["supported"] is False
